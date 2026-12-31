"""Match time–frequency maps across fits and test rank stability by omission."""

from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

from .design import BANDS, CONDITIONS, PAIRS
from .mcca import fit_group


def load_fits(features):
    """Load view-aligned reconstructions and projections without pickle."""
    records = {}
    for condition in CONDITIONS:
        with np.load(Path(features) / f"{condition}_MCCA.npz", allow_pickle=False) as z:
            ids, views, p = z["subjects"], z["X_reconstructed"], z["P"]
        if (
            len(set(ids)) != len(ids)
            or views.shape != (len(ids), 1500, 19)
            or p.shape != (len(ids), 1500, 3)
        ):
            raise ValueError(f"Unexpected archive layout for {condition}")
        records[condition] = (ids, views, p)
    return records


def assignment(r):
    """Return the best permutation and its mean |r| advantage over the runner-up."""
    if r.shape != (3, 3) or not np.isfinite(r).all():
        raise ValueError("Expected a finite 3 by 3 map-correlation matrix")
    ranks = sorted(
        ((np.abs(r[np.arange(3), p]).mean(), p) for p in permutations(range(3))),
        key=lambda item: -item[0],
    )
    return ranks[0][1], ranks[0][0] - ranks[1][0]


def correlate(left, right):
    return np.corrcoef(left.T, right.T)[:3, 3:]


def match_maps(features: Path, out: Path, *, leave_one_out=True):
    """Refit only the group stage, and count only pairs affected by the omission."""
    records = load_fits(features)
    full = {code: p.mean(0) for code, (_, _, p) in records.items()}
    population = sorted({s for ids, _, _ in records.values() for s in ids})
    if leave_one_out and any(len(ids) < 3 for ids, _, _ in records.values()):
        raise ValueError("Leave-one-out matching requires at least three people per condition")
    rows, omitted, summary = [], [], []
    for a, b in PAIRS:
        r = correlate(full[a], full[b])
        best, gap = assignment(r)
        pair = dict(condition_a=CONDITIONS[a], condition_b=CONDITIONS[b])
        for i, j in np.ndindex(3, 3):
            rows.append(
                dict(
                    **pair,
                    rank_a=i + 1,
                    rank_b=j + 1,
                    signed_r=r[i, j],
                    abs_r=abs(r[i, j]),
                    selected=best[i] == j,
                )
            )
        summary.append(
            dict(
                **pair,
                best_order=" ".join(str(j + 1) for j in best),
                mean_abs_r_gap=gap,
                unique=gap > 1e-12,
                **{f"r{i+1}": r[i, j] for i, j in enumerate(best)},
            )
        )

    if leave_one_out:
        for subject in population:
            maps = full.copy()
            changed = set()
            for code, (ids, views, _) in records.items():
                if subject in ids:
                    maps[code] = fit_group(views[ids != subject])[0].mean(0)
                    changed.add(code)
            for a, b in PAIRS:
                if a not in changed and b not in changed:
                    continue
                r = correlate(maps[a], maps[b])
                best, gap = assignment(r)
                omitted.append(
                    dict(
                        omitted_participant=subject,
                        condition_a=CONDITIONS[a],
                        condition_b=CONDITIONS[b],
                        best_order=" ".join(str(j + 1) for j in best),
                        mean_abs_r_gap=gap,
                        same_rank=best == (0, 1, 2) and gap > 1e-12,
                        **{f"r{i+1}": r[i, j] for i, j in enumerate(best)},
                    )
                )
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(out / "map_correlations.csv", index=False)
    table = pd.DataFrame(summary)
    if omitted:
        loo = pd.DataFrame(omitted)
        loo.to_csv(out / "leave_one_out.csv", index=False)
        keys = ["condition_a", "condition_b"]
        counts = loo.groupby(keys).same_rank.agg(loo_matches="sum", loo_pairs="size")
        table = table.join(counts, on=keys)
    table.to_csv(out / "matching.csv", index=False)


def pooled_sensitivity(features, out, *, bootstraps, seed):
    """Optional single fit over all participant–condition reconstructions."""
    from .stats import fit_scores

    records = load_fits(features)
    native, _ = fit_group(np.concatenate([x for _, x, _ in records.values()]))
    chunks = np.split(native, np.cumsum([len(ids) for ids, _, _ in records.values()])[:-1])
    corr = np.stack(
        [
            correlate(saved.mean(0), chunk.mean(0))
            for (_, _, saved), chunk in zip(records.values(), chunks, strict=True)
        ]
    )
    best, gap = assignment(np.abs(corr).mean(0))
    signs = np.sign(corr[0, np.arange(3), best])
    if gap < 1e-12 or not signs.all():
        raise ValueError("Indeterminate pooled rank assignment or orientation")
    rows, assignments = [], []
    for k, (code, chunk) in enumerate(zip(records, chunks, strict=True)):
        # One global permutation and orientation anchored to Real+Prop.
        for i, j in enumerate(best):
            assignments.append((code, i + 1, j + 1, signs[i], corr[k, i, j]))
        for subject, score in zip(records[code][0], chunk[:, :, best] * signs, strict=True):
            for i, tf in enumerate(score.T.reshape(3, 50, 30), 1):
                for band, (low, high) in BANDS.items():
                    rows.append(
                        (subject, code, f"component{i}", band, tf[low - 1 : high].mean())
                    )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        assignments, columns=["condition", "rank", "native_rank", "sign", "native_r"]
    ).to_csv(out / "alignment.csv", index=False)
    scores = pd.DataFrame(
        rows, columns=["subject", "condition", "component", "frequency", "mean_power"]
    )
    scores.to_csv(out / "scores.csv", index=False)
    fit_scores(scores, out, bootstraps=bootstraps, seed=seed)
