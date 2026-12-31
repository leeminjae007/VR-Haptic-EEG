"""Describe the overlap of participant sets and matched retention rates."""

import json
from pathlib import Path

import pandas as pd
from statsmodels.stats.contingency_tables import cochrans_q

from .design import CONDITIONS


def retention(features: Path, out: Path, *, planned=None):
    scores = pd.read_csv(features / "scores.csv", dtype={"subject": str})
    included = scores[["subject", "condition"]].drop_duplicates()
    if included.isna().any().any() or set(included.condition) != set(CONDITIONS):
        raise ValueError("Expected labeled observations from all four conditions")
    wide = pd.crosstab(included.subject, included.condition).loc[:, list(CONDITIONS)]
    if planned is not None and planned < len(wide):
        raise ValueError("Planned sample is smaller than the observed participant count")
    wide = wide.rename(columns=CONDITIONS)
    counts = wide.sum(axis=0).to_frame("included")
    if planned is not None:
        counts["excluded"] = planned - counts.included
        counts["inclusion_rate"] = counts.included / planned
    stats = dict(
        included_records=len(included),
        contributors=len(wide),
        complete=int(wide.all(axis=1).sum()),
        planned_per_condition=planned,
    )
    if planned is not None:
        stats["no_retained_conditions"] = planned - len(wide)
    # Subjects excluded from every block add zero to both parts of Q.
    if (wide.nunique(axis=1) > 1).any():
        test = cochrans_q(wide.to_numpy())
        stats.update(cochran_q=float(test.statistic), df=int(test.df), p=float(test.pvalue))
    out.mkdir(exist_ok=True, parents=True)
    counts.to_csv(out / "counts.csv")
    (wide.T @ wide).to_csv(out / "overlap.csv")
    (out / "retention.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
