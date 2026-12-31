"""Continuous EEGLAB recordings to time–frequency maps and MCCA band scores."""

from collections.abc import Iterable
from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
from scipy.signal import resample
from threadpoolctl import threadpool_limits

from .design import BANDS, COMPONENTS, CONDITIONS
from .mcca import fit_group, fit_trials

FS = 300
CHANNELS = 19
TRIALS = 24
SAMPLES = 3 * FS
TIME_BINS = 30
FREQUENCIES = np.arange(1, 51)
WAVELET = "cmor1.0-1.0"
SCALES = pywt.frequency2scale(WAVELET, FREQUENCIES * (1 / FS))


def _power(data):
    coefficients, _ = pywt.cwt(data, SCALES, WAVELET, sampling_period=1 / FS, axis=-1)
    return np.abs(coefficients) ** 2


def trial_views(data):
    """Convert a recording in volts to (24 trials, 50 × 30 points, 19 channels)."""
    data = np.asarray(data, dtype=np.float64)
    start = 2 * FS
    end = start + TRIALS * SAMPLES
    if (
        data.ndim != 2
        or data.shape[0] != CHANNELS
        or (data.shape[1] - start) // SAMPLES != TRIALS
    ):
        raise ValueError(
            "Expected 19 channels and exactly 24 complete trials after the baseline"
        )
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite EEG samples in recording")

    # MNE's original crop(0, 2) includes both endpoints. The final reference
    # sample at 2.000 s is also the first sample of the first trial.
    reference = _power(data[:, : start + 1]).mean(axis=-1, keepdims=True)
    trials = data[:, start:end].reshape(CHANNELS, TRIALS, SAMPLES).transpose(1, 0, 2)
    views = []
    for trial in trials:
        with np.errstate(divide="raise", invalid="raise"):
            db = 10 * np.log10(_power(trial) / (reference + 1e-10))
        down = resample(db, TIME_BINS, axis=-1)
        views.append(down.transpose(0, 2, 1).reshape(-1, CHANNELS))
    return np.stack(views)


@dataclass
class _Recording:
    reconstructed: np.ndarray
    scores: np.ndarray
    regression: np.ndarray
    sensor: np.ndarray


def _within_subject(data):
    views = trial_views(data)
    scores, _ = fit_trials(views)
    mean_scores = scores.mean(axis=0)
    # Regress each channel of the mean ERSP onto the three mean score vectors.
    beta = np.linalg.lstsq(mean_scores, views.mean(axis=0), rcond=None)[0]
    sensor = views.reshape(TRIALS, len(FREQUENCIES), TIME_BINS, CHANNELS).mean(axis=(2, 3))
    return _Recording(mean_scores @ beta, scores, beta, sensor)


def _summarize(recording, group_scores, weights, subject, condition):
    # Apply one channel reconstruction and one centered group projection to
    # every trial. The average must recover this participant's group scores.
    center = recording.reconstructed.mean(axis=0)
    projected = (recording.scores @ recording.regression - center) @ weights
    np.testing.assert_allclose(projected.mean(axis=0), group_scores, atol=1e-9, rtol=1e-7)
    by_trial = projected.reshape(TRIALS, len(FREQUENCIES), TIME_BINS, 3).mean(axis=2)
    maps = group_scores.T.reshape(3, len(FREQUENCIES), TIME_BINS)
    scores, trials = [], []
    for band, (low, high) in BANDS.items():
        bins = (low <= FREQUENCIES) & (FREQUENCIES <= high)
        means = maps[:, bins].mean(axis=(1, 2))
        for component, value in zip(COMPONENTS, means, strict=True):
            scores.append((subject, condition, component, band, value))
        sensor = recording.sensor[:, bins].mean(axis=1)
        for index, values in enumerate(by_trial[:, bins].mean(axis=1)):
            trials.append((subject, condition, band, index + 1, sensor[index], *values))
    return scores, trials


def extract_arrays(records: Iterable[tuple[str, str, np.ndarray]], out: Path):
    """Analyze (subject, condition, volts) tuples, preserving IDs through both fits."""
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    grouped = {condition: {} for condition in CONDITIONS}
    with threadpool_limits(limits=1, user_api="blas"):
        for subject, condition, data in records:
            if not isinstance(subject, str) or not subject.strip() or condition not in grouped:
                raise ValueError("Expected a string participant ID and condition 1_8 to 4_8")
            if subject in grouped[condition]:
                raise ValueError(f"Duplicate recording for {subject}, condition {condition}")
            grouped[condition][subject] = _within_subject(data)

    for condition, participants in grouped.items():
        if len(participants) < 2:
            raise ValueError(f"Condition {condition} needs at least two participants")

    scores, trials = [], []
    for condition, participants in grouped.items():
        ids = sorted(participants)
        xs = np.stack([participants[subject].reconstructed for subject in ids])
        p, w = fit_group(xs)
        np.savez(out / f"{condition}_MCCA.npz", subjects=ids, X_reconstructed=xs, P=p, W=w)
        for subject, group_scores, weights in zip(ids, p, w, strict=True):
            full, by_trial = _summarize(
                participants[subject], group_scores, weights, subject, condition
            )
            scores.extend(full)
            trials.extend(by_trial)

    keys = ["subject", "condition"]
    score_columns = keys + ["component", "frequency", "mean_power"]
    trial_columns = keys + ["band", "trial", "sensor_dB", *COMPONENTS]
    pd.DataFrame(scores, columns=score_columns).to_csv(out / "scores.csv", index=False)
    pd.DataFrame(trials, columns=trial_columns).to_csv(out / "trial_scores.csv", index=False)


def _recordings(qc):
    import mne

    files = sorted(qc.glob("subject_*_[1-4]_8.set"))
    if not files:
        raise FileNotFoundError(f"No task 8 EEGLAB .set files found in {qc}")
    names = None
    for path in files:
        subject, condition, task = path.stem.removeprefix("subject_").rsplit("_", 2)
        raw = mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR").pick("eeg")
        if raw.info["sfreq"] != FS or len(raw.ch_names) != CHANNELS:
            raise ValueError(f"{path.name} must contain 19 EEG channels sampled at 300 Hz")
        if names is None:
            names = raw.ch_names
        if raw.ch_names != names:
            raise ValueError(f"Inconsistent channel names or order in {path.name}")
        yield subject, f"{condition}_{task}", raw.get_data()


def extract(qc: Path, out: Path):
    """Analyze QC-passed subject_<id>_<condition>_8.set files, paired with .fdt if external."""
    # MNE can import Numba on systems with a read-only Python installation.
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(out).resolve() / ".cache" / "numba"))
    extract_arrays(_recordings(Path(qc)), out)
