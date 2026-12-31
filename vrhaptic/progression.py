"""Exploratory within-condition changes from trials 1–12 to trials 13–24.

These tests cannot separate condition from presentation order. The change
interaction tests whether the four condition means of late minus early differ.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2, false_discovery_control, norm, t, ttest_rel
from statsmodels.formula.api import mixedlm
from threadpoolctl import threadpool_limits

from .design import BANDS, COMPONENTS, CONDITIONS, PAIRS

MEASURES = [*COMPONENTS, "sensor_dB"]
CONTRAST = np.eye(4)[1:] - np.eye(4)[0]
AVERAGE = np.full(4, 0.25)


def _half_means(raw):
    keys = ["subject", "condition", "band"]
    if (
        raw[keys].isna().any().any()
        or raw.duplicated(keys + ["trial"]).any()
        or not raw.trial.isin(range(1, 25)).all()
        or not raw.groupby(keys).size().eq(24).all()
        or not np.isfinite(raw[MEASURES]).all().all()
        or set(raw.condition) != set(CONDITIONS)
        or set(raw.band) != set(BANDS)
        or not raw.groupby(keys[:2]).band.nunique().eq(len(BANDS)).all()
    ):
        raise ValueError(
            "Expected all four conditions and 24 finite trials per recording and band."
        )
    counts = raw[keys[:2]].drop_duplicates()
    if (
        counts.subject.nunique() < 4
        or counts.groupby("condition").size().min() < 3
        or counts.subject.is_unique
    ):
        raise ValueError("Need repeated measures, at least 4 participants and 3 per condition.")
    if counts.subject.nunique() < 10:
        warnings.warn("Few independent participants. Treat progression tests as exploratory.")
    raw = raw.assign(half=np.where(raw.trial <= 12, "early", "late"))
    long = raw.melt(id_vars=keys + ["half"], value_vars=MEASURES, var_name="measure")
    means = long.groupby(keys + ["measure", "half"]).value.mean().unstack().reset_index()
    means["change"] = means.late - means.early
    return means


def _wild_bootstrap(changes, draws, seed):
    """Studentized, participant-cluster wild bootstrap with HC2 leverage correction."""
    n = changes.count().to_numpy()
    mu = changes.mean().to_numpy()
    observed = changes.notna().to_numpy()
    adjustment = np.sqrt(1 - 1 / n)
    centered = (changes - mu).fillna(0).to_numpy()
    influence = centered / n / adjustment
    change = mu @ AVERAGE
    se = np.linalg.norm(influence @ AVERAGE)
    residuals = influence @ CONTRAST.T
    if se <= 0 or np.linalg.matrix_rank(residuals) < 3:
        raise ValueError("Insufficient variation for the bootstrap covariance.")
    effect = CONTRAST @ mu
    wald = effect @ np.linalg.solve(residuals.T @ residuals, effect)

    # Reusing the seed and sorted participant order yields the same signs across
    # measures. Each participant gets one sign across all available conditions.
    rng = np.random.default_rng(seed)
    errors = np.empty(draws)
    exceed = 0
    chunk = min(2048, max(1, 65536 // len(changes)))
    for start in range(0, draws, chunk):
        stop = min(start + chunk, draws)
        signs = rng.choice([-1.0, 1.0], size=(stop - start, len(changes)))
        simulated = signs @ influence
        pseudo = signs[:, :, None] * (centered / adjustment)
        centered_star = pseudo - simulated[:, None, :] * observed
        influence_star = centered_star / (n * adjustment)
        cov = influence_star.transpose(0, 2, 1) @ influence_star
        variance = AVERAGE @ cov @ AVERAGE
        if np.any(variance <= 0):
            raise ValueError("Zero variance in a wild bootstrap draw.")
        errors[start:stop] = np.abs(simulated @ AVERAGE) / np.sqrt(variance)
        null = simulated @ CONTRAST.T
        matrix = CONTRAST @ cov @ CONTRAST.T
        if np.any(np.linalg.matrix_rank(matrix) < 3):
            raise ValueError("Singular bootstrap interaction covariance. Check sample size.")
        solution = np.linalg.solve(matrix, null[:, :, None])
        exceed += np.count_nonzero(np.sum(solution[:, :, 0] * null, axis=1) >= wald)
    margin = np.quantile(errors, 0.95) * se
    return dict(
        mean_change=change,
        CI_low=change - margin,
        CI_high=change + margin,
        p_half=(1 + np.count_nonzero(errors >= abs(change / se))) / (1 + draws),
        interaction_Wald=wald,
        p_interaction=(1 + exceed) / (1 + draws),
    )


def _change_model(block):
    """Fit a participant random intercept to within-recording changes."""
    scale = block.change.std()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("No variation in change scores.")
    data = block.assign(scaled=block.change / scale)
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        fit = mixedlm("scaled ~ 0 + C(condition)", data, groups=data.subject).fit(
            method="powell", reml=True
        )
    fixed = fit.fe_params.to_numpy() * scale
    cov = fit.cov_params().to_numpy()[:4, :4] * scale**2
    if not fit.converged or not np.isfinite(cov).all() or np.linalg.eigvalsh(cov).min() <= 0:
        raise ValueError("Unreliable change model. Check convergence and sample size.")
    effect = CONTRAST @ fixed
    wald = effect @ np.linalg.solve(CONTRAST @ cov @ CONTRAST.T, effect)
    se = np.sqrt(AVERAGE @ cov @ AVERAGE)
    change = fixed.mean()
    return dict(
        mean_change=change,
        CI_low=change - 1.96 * se,
        CI_high=change + 1.96 * se,
        p_half=2 * norm.sf(abs(change / se)),
        interaction_Wald=wald,
        p_interaction=chi2.sf(wald, 3),
        converged=fit.converged,
        random_variance=fit.cov_re.iloc[0, 0] * scale**2,
        residual_variance=fit.scale * scale**2,
        warnings=" | ".join(dict.fromkeys(str(m.message) for m in messages)),
    )


def _paired(group):
    n = len(group)
    change = group.change.mean()
    sem = group.change.sem()
    if not np.isfinite(sem) or sem <= 0:
        raise ValueError("Insufficient variation for a paired t-test.")
    margin = t.ppf(0.975, n - 1) * sem
    test = ttest_rel(group.late, group.early)
    return dict(
        n=n,
        early=group.early.mean(),
        late=group.late.mean(),
        change=change,
        CI_low=change - margin,
        CI_high=change + margin,
        t=test.statistic,
        p=test.pvalue,
    )


def progression(features: Path, out: Path, *, draws=99999, seed=20261213) -> None:
    """Analyze trial_scores.csv. Correct 40 tests per method and 80 paired tests.

    Each 40-test family comprises 20 overall time effects and 20 interactions
    (three components and one sensor summary, each in five frequency bands).
    """
    if not isinstance(draws, int) or draws < 1:
        raise ValueError("draws must be a positive integer.")
    if draws < 1000:
        warnings.warn("Few wild bootstrap draws. Use this setting for testing only.")
    raw = pd.read_csv(Path(features) / "trial_scores.csv", dtype={"subject": str})
    means = _half_means(raw)
    bootstrap, models, pairs, paired = [], [], [], []
    with threadpool_limits(limits=1):
        for (measure, band), block in means.groupby(["measure", "band"]):
            key = dict(measure=measure, band=band)
            matrix = block.pivot(index="subject", columns="condition", values="change")
            matrix = matrix.sort_index().reindex(columns=list(CONDITIONS))
            try:
                bootstrap.append(dict(**key, **_wild_bootstrap(matrix, draws, seed)))
                models.append(dict(**key, **_change_model(block)))
                for code, group in block.groupby("condition"):
                    paired.append(dict(**key, condition=CONDITIONS[code], **_paired(group)))
            except (ValueError, np.linalg.LinAlgError) as exc:
                raise ValueError(f"{measure} {band}: {exc}") from exc
            averages = block.groupby("condition")[["early", "late"]].mean()
            for a, b in PAIRS:
                early, late = averages.loc[a] - averages.loc[b]
                pairs.append(
                    dict(
                        **key,
                        A=CONDITIONS[a],
                        B=CONDITIONS[b],
                        early_difference=early,
                        late_difference=late,
                        same_direction=early * late > 0,
                    )
                )

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for rows, name in [(bootstrap, "overall_tests.csv"), (models, "change_lmm.csv")]:
        frame = pd.DataFrame(rows)
        p = frame[["p_half", "p_interaction"]].to_numpy().ravel()
        frame[["BH40_half", "BH40_interaction"]] = false_discovery_control(p).reshape(-1, 2)
        frame.to_csv(out / name, index=False)
    tests = pd.DataFrame(paired)
    tests["BH80"] = false_discovery_control(tests.p)
    tests.to_csv(out / "within_condition.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "descriptive_pairs.csv", index=False)
    means.to_csv(out / "participant_halves.csv", index=False)
