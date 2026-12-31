"""Numerical and indexing checks without study recordings."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from vrhaptic import features
from vrhaptic.mcca import fit_group, fit_trials


class MccaTests(unittest.TestCase):
    def test_shapes_orientation_and_offsets(self):
        rng = np.random.default_rng(27)
        shared = rng.normal(size=(1, 100, 3)) @ rng.normal(size=(4, 3, 19))
        x = shared + rng.normal(size=shared.shape)
        for fit in (fit_trials, fit_group):
            p, w = fit(x)
            self.assertEqual(w.shape, (4, 19, 3))
            np.testing.assert_allclose(p, (x - x.mean(axis=1, keepdims=True)) @ w)
            common = p.sum(axis=0)
            peak = np.argmax(np.abs(common), axis=0)
            self.assertTrue(np.all(common[peak, np.arange(3)] > 0))
            offset, _ = fit(x + rng.normal(size=(4, 1, 19)))
            np.testing.assert_allclose(offset, p, atol=1e-10)

    def test_unregularized_score_normalization(self):
        x = np.random.default_rng(34).normal(size=(4, 120, 19))
        p, _ = fit_trials(x)
        np.testing.assert_allclose(sum(s.T @ s for s in p), np.eye(3), atol=1e-12)
        self.assertTrue(np.all(np.diff(np.linalg.norm(p.sum(axis=0), axis=0)) < 0))

    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            fit_trials(np.zeros((2, 80, 19)))
        with self.assertRaises(ValueError):
            features.trial_views(np.zeros((19, 22199)))


class ExtractionTests(unittest.TestCase):
    def test_morlet_peak(self):
        t = np.arange(features.SAMPLES) / features.FS
        power = features._power(1e-5 * np.sin(2 * np.pi * 10 * t))
        self.assertEqual(features.FREQUENCIES[power.mean(axis=-1).argmax()], 10)

    def test_baseline_and_time_frequency_order(self):
        lengths = []

        def fake_power(data):
            lengths.append(data.shape[-1])
            # A fixed reference and trial-dependent powers make the baseline,
            # integer frequency bins and channel ordering independently visible.
            if len(lengths) == 1:
                self.assertEqual(data[0, -1], 600)
                return np.ones((50, 19, 1))
            values = np.arange(50)[:, None] + np.arange(19)[None, :] + data[0, 0]
            return np.repeat(values[:, :, None], 30, axis=-1)

        with patch.object(features, "_power", side_effect=fake_power):
            views = features.trial_views(np.tile(np.arange(22200), (19, 1)))
        self.assertEqual(lengths, [601] + [900] * 24)
        self.assertEqual(views.shape, (24, 1500, 19))
        self.assertAlmostEqual(
            views[1, 3 * 30 + 9, 6], 10 * np.log10((1500 + 3 + 6) / (1 + 1e-10))
        )

    def test_subject_order_and_projection(self):
        rng = np.random.default_rng(18)

        def fake_recording(fingerprint):
            q = rng.normal(size=(24, 1500, 3))
            beta = rng.normal(size=(3, 19))
            sensor = np.full((24, 50), fingerprint)
            return features._Recording(q.mean(axis=0) @ beta, q, beta, sensor)

        records = [(s, c, int(s)) for c in features.CONDITIONS for s in ("03", "01")]
        with tempfile.TemporaryDirectory() as target:
            out = Path(target)
            with patch.object(features, "_within_subject", side_effect=fake_recording):
                features.extract_arrays(records, out)
            with np.load(out / "1_8_MCCA.npz", allow_pickle=False) as result:
                self.assertEqual(list(result["subjects"]), ["01", "03"])
            trial = pd.read_csv(out / "trial_scores.csv", dtype={"subject": str})
            np.testing.assert_array_equal(trial.sensor_dB, trial.subject.astype(int))
            full = pd.read_csv(out / "scores.csv", dtype={"subject": str})
            keys = ["subject", "condition", "frequency"]
            expected = full.pivot(index=keys, columns="component", values="mean_power")
            means = (
                trial.rename(columns={"band": "frequency"}).groupby(keys)[list(expected)].mean()
            )
            self.assertTrue(means.index.equals(expected.index))
            np.testing.assert_allclose(means, expected, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
