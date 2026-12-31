"""Generate artificial waveforms for an end-to-end smoke test, in volts."""

import numpy as np

from .design import CONDITIONS
from .features import CHANNELS, FS, SAMPLES, TRIALS


def synthetic_recordings(seed=42, participants=8):
    """Yield continuous EEG-like arrays. No human data inform the simulation."""
    rng = np.random.default_rng(seed)
    t = np.arange(SAMPLES) / FS
    # Cue-locked bursts, background alpha and independent channel noise.
    bursts = np.exp(-0.5 * ((t - 1.35) / 0.22) ** 2)
    oscillations = np.sin(2 * np.pi * np.outer([6, 10, 18, 36], t))
    length = 2 * FS + TRIALS * SAMPLES
    for index in range(participants):
        spatial = rng.normal(size=(CHANNELS, 4))
        gain = rng.uniform(0.7, 1.3)
        for number, condition in enumerate(CONDITIONS):
            # Leave some blocks out to exercise the unbalanced design.
            if index >= 5 and number == index % len(CONDITIONS):
                continue
            raw = rng.normal(0, 5e-6, size=(CHANNELS, length))
            raw += spatial[:, 1:2] * 2e-6 * np.sin(2 * np.pi * 10 * np.arange(length) / FS)
            strength = gain * rng.uniform(0.6, 1.5, (4, 1))
            for trial in range(TRIALS):
                start = 2 * FS + trial * SAMPLES
                phase = rng.integers(-20, 21)
                source = strength * np.roll(oscillations, phase, axis=1)
                raw[:, start : start + SAMPLES] += 2e-6 * (spatial @ source) * bursts
            yield f"demo-{index + 1:02d}", condition, raw
