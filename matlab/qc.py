"""Apply the task-8 recording exclusion rules to EEGLAB processing logs."""

import argparse
from pathlib import Path
import re
import shutil

import pandas as pd


STEM = re.compile(r"subject_([A-Za-z0-9-]+)_([1-4]_8)_log\.txt")
CONDITIONS = ("1_8", "2_8", "3_8", "4_8")


def decision(channels, initial, final):
    """Count each recording once, at the first failed check."""
    if channels >= 9:
        return "channel"
    if initial is None:
        return "unscored"
    if initial <= 7:
        return "initial"
    if final is None:
        return "unscored"
    return "final" if final <= 20 else "pass"


def parse_log(text):
    """Read the same first and last 'Keeping' percentages as the QC notebook."""
    channels = re.findall(r"^\s*\S+\s+(\d+)\s+channel\(s\)\.\.\.\s*$", text, re.M)
    keeping = re.findall(r"^\s*Keeping\s+([\d.]+)%", text, re.M)
    initial = float(keeping[0]) if keeping else None
    final = float(keeping[-1]) if keeping else None
    if "ASR percentage unavailable" in text:
        initial = final = None
    if any(not 0 <= float(value) <= 100 for value in keeping):
        raise ValueError("Invalid retention percentage")
    count = int(channels[-1]) if channels else 0
    totals = re.findall(r"Finding (\d+) ICA components", text, re.I)
    removed = re.findall(r"Computing projection and removing (\d+) components?", text, re.I)
    return dict(
        channels_removed=count,
        initial_keeping_pct=initial,
        final_keeping_pct=final,
        ics_total=int(totals[0]) if len(totals) == 1 else None,
        ics_removed=int(removed[0]) if len(removed) == 1 else None,
        decision=decision(count, initial, final),
    )


def summarize(records, planned=None):
    """Summarize exclusions for all logs and artifact metrics for retained rows."""
    rows = []
    for condition in CONDITIONS:
        group = records.loc[records.condition == condition]
        retained = group.loc[group.decision == "pass"]
        row = dict(condition=condition, logs=len(group))
        if planned is not None:
            if planned < len(group):
                raise ValueError("More logs than planned records in a condition.")
            row.update(planned=planned, missing_logs=planned - len(group))
        for label in ("channel", "initial", "final", "unscored", "pass"):
            row[label] = int((group.decision == label).sum())
        for col in (
            "channels_removed",
            "initial_keeping_pct",
            "final_keeping_pct",
            "ics_total",
            "ics_removed",
        ):
            values = retained[col].dropna().astype(float)
            row[col + "_n"] = len(values)
            row[col + "_mean"] = values.mean()
            row[col + "_sd"] = values.std(ddof=1)
            if col in ("ics_total", "ics_removed"):
                row[col + "_sum"] = values.sum(min_count=1)
            if col == "ics_removed":
                for q, label in ((0.25, "q1"), (0.5, "median"), (0.75, "q3")):
                    row[col + "_" + label] = values.quantile(q)
        rows.append(row)
    return pd.DataFrame(rows)


def run(source: Path, output: Path, planned=None, copy_to=None):
    rows = []
    for path in sorted(source.glob("subject_*_log.txt")):
        match = STEM.fullmatch(path.name)
        if match:
            metrics = parse_log(path.read_text(encoding="utf-8", errors="replace"))
            rows.append(dict(subject=match[1], condition=match[2], **metrics))
    if not rows:
        raise FileNotFoundError("No task-8 logs found in the input directory.")
    records = pd.DataFrame(rows)
    summary = summarize(records, planned)
    if copy_to is not None:
        files = [
            source / f"subject_{r.subject}_{r.condition}.{ext}"
            for r in records.itertuples()
            if r.decision == "pass"
            for ext in ("set", "fdt")
        ]
        for path in files:
            if not path.is_file():
                raise FileNotFoundError(path)
        if copy_to.exists():
            raise FileExistsError("Choose a fresh directory for the retained files.")
        copy_to.mkdir(parents=True)
        for path in files:
            shutil.copy2(path, copy_to / path.name)
    output.mkdir(parents=True, exist_ok=True)
    records.to_csv(output / "records.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--planned", type=int, help="Planned recordings per condition")
    parser.add_argument(
        "--copy-to", type=Path, help="New directory for passing .set/.fdt pairs"
    )
    args = parser.parse_args()
    print(
        run(args.input, args.output, args.planned, args.copy_to)
        .iloc[:, :9]
        .to_string(index=False)
    )
