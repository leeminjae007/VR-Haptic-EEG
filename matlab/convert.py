"""Convert one headerless task-8 DSI export to an EEGLAB dataset."""

import argparse
from pathlib import Path
import re

import mne
import numpy as np
import pandas as pd


CHANNELS = ("Fp1 Fp2 Fz F3 F4 F7 F8 Cz C3 C4 T7 T8 Pz P3 P4 P7 P8 O1 O2 A1 A2").split()
CONDITIONS = ("1_8", "2_8", "3_8", "4_8")


def convert(source: Path, output: Path, subject: str, condition: str) -> Path:
    """Follow the study's batch conversion, preserving the acquisition scale."""
    if not re.fullmatch(r"[A-Za-z0-9-]+", subject) or condition not in CONDITIONS:
        raise ValueError("Use an alphanumeric alias and a valid task-8 condition.")
    dest = output / f"subject_{subject}_{condition}.set"
    if dest.exists() or dest.with_suffix(".fdt").exists():
        raise FileExistsError(dest)
    frame = pd.read_csv(source, header=None)
    if frame.shape[1] != 4 + len(CHANNELS) + 1:
        raise ValueError("Expected 4 metadata fields, 21 channels and a label.")
    # The study's DSI batch files have the newest sample first.
    data = frame.iloc[::-1, 4:-1].to_numpy(dtype=float).T
    if not np.isfinite(data).all():
        raise ValueError("Missing or non-finite EEG sample")
    raw = mne.io.RawArray(data, mne.create_info(CHANNELS, 300, "eeg"), verbose=False)
    raw.set_montage("standard_1020")
    output.mkdir(parents=True, exist_ok=True)
    mne.export.export_raw(dest, raw, fmt="eeglab", overwrite=False, verbose=False)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--subject", required=True, help="Pseudonymous participant alias")
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    args = parser.parse_args()
    print(convert(args.csv, args.output, args.subject, args.condition))
