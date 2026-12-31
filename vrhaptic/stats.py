"""Participant-level mixed models, contrasts and sensitivity analyses.

The default analyses keep the ID paired with each recording and use the full
fixed-effect covariance. Historical replay is opt-in and isolated in legacy/.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, norm
from statsmodels.formula.api import mixedlm
from threadpoolctl import threadpool_limits

from .design import BANDS, COMPONENTS, CONDITIONS, PAIRS

RECORD = ["subject", "condition"]
KEY = RECORD + ["frequency", "component"]
Z95 = norm.ppf(0.975)


def _validated(scores, components=COMPONENTS):
    scores = scores[KEY + ["mean_power"]].copy()
    if (
        scores.isna().any().any()
        or scores.subject.astype(str).str.strip().eq("").any()
        or not np.isfinite(scores.mean_power).all()
    ):
        raise ValueError("Missing IDs or nonfinite scores.")
    if scores.duplicated(KEY).any():
        raise ValueError("Duplicate participant, condition, band and component.")
    if (
        set(scores.condition) != set(CONDITIONS)
        or set(scores.frequency) != set(BANDS)
        or set(scores.component) != set(components)
    ):
        raise ValueError("Unexpected conditions, bands or components.")
    if not scores.groupby(RECORD).size().eq(len(components) * len(BANDS)).all():
        raise ValueError("Incomplete feature grid within a recording.")
    if scores.groupby("condition").subject.nunique().min() < 2:
        raise ValueError("Each condition requires at least two participants.")
    if scores.drop_duplicates(RECORD).subject.is_unique:
        raise ValueError("No repeated measurements for a participant random intercept.")
    return scores


def _trial_summaries(scores, trials):
    """Hold spatial filters fixed and average the first and last 12 trials."""
    trials = trials.rename(columns={"band": "frequency"})
    keys = RECORD + ["frequency"]
    if (
        trials[keys].isna().any().any()
        or trials.duplicated(keys + ["trial"]).any()
        or not trials.trial.isin(range(1, 25)).all()
        or not trials.groupby(keys).size().eq(24).all()
        or not np.isfinite(trials[[*COMPONENTS, "sensor_dB"]]).all().all()
    ):
        raise ValueError("Expected 24 distinct, finite trials per recording and band.")
    if set(trials.groupby(keys).groups) != set(scores.groupby(keys).groups):
        raise ValueError("Recording or band keys differ between score files.")
    halves = {}
    for name, mask in [("early", trials.trial <= 12), ("late", trials.trial > 12)]:
        means = trials.loc[mask].groupby(keys)[list(COMPONENTS)].mean().reset_index()
        long = means.melt(id_vars=keys, var_name="component", value_name="mean_power")
        halves[name] = scores[KEY].merge(long, on=KEY, validate="1:1")
    average = (halves["early"].mean_power + halves["late"].mean_power) / 2
    if not np.allclose(average, scores.mean_power, atol=1e-8, rtol=1e-7):
        raise ValueError("Trial means do not reconstruct the full-recording scores.")
    sensor = trials.groupby(keys, sort=False).sensor_dB.mean().reset_index()
    sensor = sensor.rename(columns={"sensor_dB": "mean_power"}).assign(component="sensor")
    return halves, sensor


def _effects(block, weights):
    """Observed pooled-SD d and percentile CIs with whole participants resampled."""
    wide = block.pivot(index="subject", columns="condition", values="mean_power")
    wide = wide.sort_index().reindex(columns=list(CONDITIONS))
    x = wide.to_numpy()
    valid = np.isfinite(x)
    # One row of counts per bootstrap draw, common to all four conditions.
    # Center per condition first to reduce cancellation in the sums of squares.
    centers = np.nanmean(x, axis=0)
    centered = np.where(valid, x - centers, 0)
    n = weights @ valid.astype(float)
    totals = weights @ centered
    means = centers + totals / np.maximum(n, 1)
    ss = weights @ (centered**2) - totals**2 / np.maximum(n, 1)
    distinct = (weights > 0).astype(int) @ valid.astype(int)
    for a, b in PAIRS:
        i, j = wide.columns.get_loc(a), wide.columns.get_loc(b)
        denom = np.maximum(n[:, i] + n[:, j] - 2, 1)
        sd = np.sqrt(np.maximum(ss[:, i] + ss[:, j], 0) / denom)
        diff = means[:, i] - means[:, j]
        usable = (n[:, i] >= 2) & (n[:, j] >= 2) & (sd > 0)
        usable &= (distinct[:, i] > 1) | (distinct[:, j] > 1)
        if not usable[0]:
            raise ValueError("Undefined Cohen's d due to zero pooled variance.")
        d = np.divide(diff, sd, where=usable, out=np.full_like(diff, np.nan))
        draws = d[1:][usable[1:]]
        lo, hi = np.quantile(draws, [0.025, 0.975]) if draws.size else (np.nan, np.nan)
        yield dict(
            n_a=int(n[0, i]),
            n_b=int(n[0, j]),
            mean_difference=diff[0],
            d=d[0],
            d_low=lo,
            d_high=hi,
            n_bootstrap=draws.size,
        )


def _model(block, historical):
    """REML random intercept model, returning estimates and covariance diagnostics."""
    groups = block["model_id" if historical else "subject"].to_numpy()
    model = mixedlm("mean_power ~ condition", block, groups=groups)
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        # The historical full analysis retried failed fits using Powell.
        # Its trial-half tables used the first fit even for nonconverged models.
        method = None if historical else "powell"
        try:
            result = model.fit(reml=True, method=method)
        except np.linalg.LinAlgError:
            if historical == "half":
                raise
            result = None
        # Replay the two documented optimizer changes even if a small change in
        # input precision makes the initial optimizer report convergence today.
        repeat_original_refit = historical == "full" and (
            block.component.iloc[0],
            block.frequency.iloc[0],
        ) in {("component1", "alpha"), ("component2", "theta")}
        retried = (
            repeat_original_refit
            or result is None
            or (not result.converged and historical != "half")
        )
        if retried:
            method = "powell" if historical else "bfgs"
            result = model.fit(reml=True, method=method)
        if not result.converged and historical != "half":
            raise RuntimeError("REML failed to converge after retry.")
        params = result.fe_params
        covariance = result.cov_params().loc[params.index, params.index].to_numpy()
    random_var = result.cov_re.iloc[0, 0]
    gls = False
    if not historical and (
        not np.isfinite(covariance).all() or np.linalg.eigvalsh(covariance).min() <= 0
    ):
        # Conditional GLS fallback for a non-positive observed-information matrix.
        x = model.exog
        v = result.scale * np.eye(len(x)) + random_var * np.equal.outer(groups, groups)
        covariance = np.linalg.inv(x.T @ np.linalg.solve(v, x))
        gls = True
    if historical:
        # Audit only: the earlier scripts omitted the covariance of coefficients.
        covariance = np.diag(np.diag(covariance))
    diagnostics = dict(
        n=len(block),
        groups=len(np.unique(groups)),
        converged=result.converged,
        optimizer=method or "default",
        retried=retried,
        random_intercept_variance=random_var,
        residual_variance=result.scale,
        covariance="diagonal_only" if historical else ("conditional_gls" if gls else "full"),
        warnings=" | ".join(dict.fromkeys(str(m.message) for m in messages)),
    )
    return params, covariance, diagnostics


def _wald(estimate, variance):
    if not np.isfinite(estimate) or not np.isfinite(variance) or variance <= 0:
        raise ValueError("Invalid estimate or model variance.")
    se = np.sqrt(variance)
    z = estimate / se
    return dict(
        estimate=estimate,
        se=se,
        ci_low=estimate - Z95 * se,
        ci_high=estimate + Z95 * se,
        z=z,
        p=2 * norm.sf(abs(z)),
    )


def _family(scores, out, bootstraps, seed, historical=None):
    """Fit all models for a single BH family and save full precision."""
    n = scores.subject.nunique()
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=bootstraps)
    weights = np.vstack([np.ones(n), counts])  # first row = original sample
    models, fixed, contrasts = [], [], []
    with threadpool_limits(limits=1):
        for (component, band), block in scores.groupby(["component", "frequency"], sort=False):
            key = dict(component=component, frequency=band)
            params, cov, diag = _model(block, historical)
            models.append({**key, **diag})
            for term, estimate, variance in zip(params.index, params, cov.diagonal()):
                fixed.append(dict(**key, term=term, **_wald(estimate, variance)))
            for (a, b), effect in zip(PAIRS, _effects(block, weights), strict=True):
                contrast = np.array(
                    [
                        int(term == f"condition[T.{a}]") - int(term == f"condition[T.{b}]")
                        for term in params.index
                    ]
                )
                test = _wald(contrast @ params, contrast @ cov @ contrast)
                contrasts.append(
                    dict(
                        **key,
                        condition_a=CONDITIONS[a],
                        condition_b=CONDITIONS[b],
                        **test,
                        **effect,
                        converged=diag["converged"],
                    )
                )

    pairs = pd.DataFrame(contrasts)
    pairs["p_adj"] = false_discovery_control(pairs.p, method="bh")
    pairs["significant"] = pairs.p_adj <= 0.05
    out.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(out / "contrasts.csv", index=False)
    pd.DataFrame(fixed).to_csv(out / "fixed_effects.csv", index=False)
    pd.DataFrame(models).to_csv(out / "models.csv", index=False)
    if not pairs.converged.all():
        warnings.warn(
            "Historical trial-half results contain nonconverged fits. See models.csv."
        )


def fit_scores(scores: pd.DataFrame, out: Path, *, bootstraps=10000, seed=42) -> None:
    """Fit 15 models and apply one BH correction across all 90 contrasts."""
    _family(_validated(scores), Path(out), bootstraps, seed)


def analyze(features: Path, out: Path, *, bootstraps=10000, seed=42, legacy_map=None) -> None:
    """Run full, early, late, complete-case and pre-MCCA sensor analyses.

    Optionally supply a separate audit-only CSV (subject,condition,model_id) to
    reproduce historical grouping and diagonal-only contrast errors. Never use
    those outputs in place of the primary analysis. A seed of 20261204 and
    10,000 draws reproduce the historical participant-bootstrap intervals.
    """
    features, out = Path(features), Path(out)
    scores = _validated(pd.read_csv(features / "scores.csv", dtype={"subject": str}))
    trials = pd.read_csv(features / "trial_scores.csv", dtype={"subject": str})
    halves, sensor = _trial_summaries(scores, trials)
    cases = scores.groupby("subject").condition.nunique()
    complete = scores[scores.subject.isin(cases.index[cases == len(CONDITIONS)])]
    families = {"full": scores, **halves, "sensor": _validated(sensor, ["sensor"])}
    if complete.subject.nunique() >= 3:
        families["complete"] = complete
    else:
        warnings.warn("Skipping complete-case models: fewer than three complete participants.")
    for name, frame in families.items():
        _family(frame, out / name, bootstraps, seed)

    if legacy_map is not None:
        warnings.warn("Audit only: historical grouping labels and diagonal-only contrasts.")
        mapping = pd.read_csv(legacy_map, dtype=str)[RECORD + ["model_id"]]
        if (
            mapping.isna().any().any()
            or mapping.duplicated(RECORD).any()
            or mapping.duplicated(["model_id", "condition"]).any()
            or set(mapping.groupby(RECORD).groups) != set(scores.groupby(RECORD).groups)
        ):
            raise ValueError("Expected a one-to-one historical label for every recording.")
        for name in ("full", "early", "late"):
            frame = families[name].merge(mapping, on=RECORD, validate="m:1")
            _family(
                frame,
                out / "legacy" / name,
                bootstraps,
                seed,
                historical="full" if name == "full" else "half",
            )
