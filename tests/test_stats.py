"""Statistical checks on synthetic unbalanced, repeated-measures data."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from vrhaptic.design import BANDS, COMPONENTS, CONDITIONS
from vrhaptic.stats import _effects, _trial_summaries, _validated, analyze


def _sample():
    rng = np.random.default_rng(11)
    scores, trials = [], []
    for index in range(10):
        subject = str(index).zfill(3)
        intercept = rng.normal(size=4)
        for j, condition in enumerate(CONDITIONS):
            if index == j:
                continue
            for band in BANDS:
                values = intercept + 0.3 * j + rng.normal(size=(24, 4))
                for trial, row in enumerate(values, 1):
                    trials.append([subject, condition, band, trial, *row])
                for comp, mean in zip(COMPONENTS, values[:, 1:].mean(axis=0)):
                    scores.append([subject, condition, band, comp, mean])
    keys = ["subject", "condition"]
    return (
        pd.DataFrame(scores, columns=keys + ["frequency", "component", "mean_power"]),
        pd.DataFrame(trials, columns=keys + ["band", "trial", "sensor_dB", *COMPONENTS]),
    )


class StatisticsTest(unittest.TestCase):
    def test_pooled_sd_and_participant_bootstrap(self):
        scores, _ = _sample()
        block = scores.query("component == 'component1' and frequency == 'theta'")
        wide = block.pivot(index="subject", columns="condition", values="mean_power")
        # Draw the first participant twice, omit the second and keep all other records.
        counts = np.ones((2, len(wide)), dtype=int)
        counts[1, :2] = [2, 0]
        first = next(_effects(block, counts))
        for row, field in zip(counts, ["d", "d_low"]):
            sampled = wide.iloc[np.repeat(np.arange(len(row)), row)]
            a, b = (sampled[name].dropna() for name in ("1_8", "2_8"))
            pooled = np.sqrt(
                ((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2)
            )
            self.assertAlmostEqual(first[field], (a.mean() - b.mean()) / pooled)
        self.assertEqual(first["n_bootstrap"], 1)

    def test_guard_against_duplicate_rows_and_misalignment(self):
        scores, trials = _sample()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            _validated(pd.concat([scores, scores.iloc[:1]]))
        with self.assertRaisesRegex(ValueError, "24 distinct"):
            _trial_summaries(scores, trials.iloc[1:])
        trials.loc[0, "component1"] += 1.0
        with self.assertRaisesRegex(ValueError, "reconstruct"):
            _trial_summaries(scores, trials)

    def test_separate_bh_families(self):
        scores, trials = _sample()
        with TemporaryDirectory() as path:
            root = Path(path)
            scores.to_csv(root / "scores.csv", index=False)
            trials.sample(frac=1, random_state=7).to_csv(root / "trial_scores.csv", index=False)
            analyze(root, root / "out", bootstraps=100)
            self.assertFalse((root / "out" / "legacy").exists())
            for name in ("full", "early", "late", "complete", "sensor"):
                folder = root / "out" / name
                pairs = pd.read_csv(folder / "contrasts.csv")
                models = pd.read_csv(folder / "models.csv")
                self.assertEqual(len(pairs), 30 if name == "sensor" else 90)
                self.assertTrue(models.groups.eq(6 if name == "complete" else 10).all())
                self.assertTrue(models.converged.all())
                self.assertTrue((pairs.ci_low < pairs.estimate).all())
                self.assertTrue((pairs.ci_high > pairs.estimate).all())
                np.testing.assert_allclose(
                    pairs.p_adj, multipletests(pairs.p, method="fdr_bh")[1], atol=1e-14
                )


if __name__ == "__main__":
    unittest.main()
