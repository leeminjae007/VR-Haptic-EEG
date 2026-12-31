import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from matlab.qc import decision, parse_log
from vrhaptic.design import BANDS, COMPONENTS, CONDITIONS, PAIRS
from vrhaptic.plot import stars
from vrhaptic.retention import retention
from vrhaptic.tables import grid


class ReportingTests(unittest.TestCase):
    def test_qc_boundaries_and_first_failure(self):
        self.assertEqual(decision(9, 7, 20), "channel")
        self.assertEqual(decision(8, 7, 20), "initial")
        self.assertEqual(decision(8, 8, 20), "final")
        self.assertEqual(decision(8, 8, 20.1), "pass")
        self.assertEqual(decision(0, None, None), "unscored")
        result = parse_log(
            "Removing 3 channel(s)...\nKeeping 13%\nKeeping 32%\n"
            "Finding 16 ICA components\nComputing projection and removing 2 components\n"
        )
        self.assertEqual(
            (result["channels_removed"], result["ics_removed"], result["decision"]),
            (3, 2, "pass"),
        )

    def test_overlap_counts_people_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rows = [(s, c) for s in ("001", "002") for c in CONDITIONS] + [("003", "1_8")]
            pd.DataFrame(rows * 15, columns=["subject", "condition"]).to_csv(
                folder / "scores.csv", index=False
            )
            retention(folder, folder, planned=4)
            report = json.loads((folder / "retention.json").read_text())
            self.assertEqual(report["included_records"], 9)
            self.assertEqual(report["complete"], 2)
            self.assertEqual(report["no_retained_conditions"], 1)
            self.assertEqual(pd.read_csv(folder / "overlap.csv", index_col=0).iloc[0, 1], 2)

    def test_grid_sorting_and_rounding(self):
        rows = [
            (k, f, CONDITIONS[a], CONDITIONS[b], 0.00099, -1.239)
            for k in COMPONENTS
            for f in BANDS
            for a, b in PAIRS
        ]
        frame = pd.DataFrame(
            rows[::-1],
            columns=["component", "frequency", "condition_a", "condition_b", "p_adj", "d"],
        )
        view = grid(frame.set_index(list(frame.columns[:4])))
        self.assertEqual(view.shape, (15, 6))
        self.assertEqual(view.iloc[0, 0], "<.001 (-1.24)")
        self.assertEqual(
            [stars(p) for p in [0.0009, 0.001, 0.01, 0.05, 0.05001]],
            ["***", "**", "*", "*", ""],
        )
