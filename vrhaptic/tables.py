"""Create compact tables and join contrasts across analysis families by label."""

from pathlib import Path

import numpy as np
import pandas as pd

from .design import BANDS, COMPONENTS, CONDITIONS, PAIRS

KEYS = ["component", "frequency", "condition_a", "condition_b"]


def grid(contrasts):
    """Return the manuscript-style 15 by 6 grid. Only round after testing."""

    def cell(row):
        p = "<.001" if row.p_adj < 0.001 else f"{row.p_adj:.3f}".removeprefix("0")
        return f"{p} ({row.d:.2f})"

    cols = [(CONDITIONS[a], CONDITIONS[b]) for a, b in PAIRS]
    index = pd.MultiIndex.from_product([COMPONENTS, BANDS], names=KEYS[:2])
    cells = contrasts.apply(cell, axis=1).unstack(KEYS[2:]).reindex(index=index, columns=cols)
    if cells.isna().any().any():
        raise ValueError("A component, frequency or condition pair is missing from the table")
    cells.columns = [f"{a} vs {b}" for a, b in cols]
    return cells


def report(models: Path):
    """Compare observed mean directions and FDR decisions without re-testing."""
    parts = {}
    for name in ("full", "early", "late", "complete", "pooled"):
        folder = models / name
        path = folder / "contrasts.csv"
        if not path.exists():
            continue
        table = pd.read_csv(path, float_precision="round_trip").set_index(
            KEYS, verify_integrity=True
        )
        grid(table).to_csv(folder / "summary.csv")
        parts[name] = table[
            ["mean_difference", "estimate", "p_adj", "d", "significant"]
        ].add_prefix(name + "_")
    wide = pd.concat(parts.values(), axis=1)
    if len(wide) != 90 or wide.isna().any().any():
        raise ValueError("Expected 90 aligned contrasts for each MCCA analysis")
    for name in parts:
        if name != "full":
            wide[f"{name}_same_direction"] = np.sign(wide.full_mean_difference) == np.sign(
                wide[f"{name}_mean_difference"]
            )
            wide[f"{name}_same_decision"] = wide.full_significant == wide[f"{name}_significant"]
    wide.to_csv(models / "comparison.csv")
    if (models / "legacy").is_dir():
        report(models / "legacy")
