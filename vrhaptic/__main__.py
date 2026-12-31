"""Command-line entry point for the gayageum EEG workflow."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform


def parser():
    cli = argparse.ArgumentParser(prog="python -m vrhaptic", description=__doc__)
    commands = cli.add_subparsers(required=True, dest="command")
    for cmd, description in [
        ("demo", "Start from generated EEG-like waveforms."),
        ("run", "Start from retained EEGLAB files."),
        ("analyze", "Reuse a previous features/ directory."),
        ("extract", "Only extract scores and maps from EEGLAB files."),
        ("progression", "Run optional paired change and interaction checks."),
    ]:
        sub = commands.add_parser(cmd, help=description)
        sub.add_argument(
            "--out", type=Path, required=True, help="New or empty output directory"
        )
        if cmd in ("run", "extract"):
            sub.add_argument(
                "--qc", type=Path, required=True, help="Directory of QC-passed EEGLAB files"
            )
        if cmd in ("analyze", "progression"):
            sub.add_argument(
                "--features",
                type=Path,
                required=True,
                help="Directory with the score CSVs and maps",
            )
        if cmd == "extract":
            continue
        if cmd == "progression":
            sub.add_argument("--draws", type=int, default=99999)
            sub.add_argument("--seed", type=int, default=20261213)
            continue
        sub.add_argument("--seed", type=int, default=20261204)
        sub.add_argument(
            "--bootstraps",
            type=int,
            default=200 if cmd == "demo" else 10000,
            help="Participant bootstrap replicates for d (0 skips intervals)",
        )
        sub.add_argument(
            "--pooled", action="store_true", help="Also estimate one joint group fit"
        )
        sub.add_argument(
            "--skip-loo", action="store_true", help="Skip leave-one-participant-out fits"
        )
        sub.add_argument("--no-figures", action="store_true")
        if cmd != "demo":
            sub.add_argument(
                "--planned", type=int, help="Number of planned recordings per condition"
            )
            sub.add_argument(
                "--legacy-map",
                type=Path,
                help="Audit earlier results using a CSV with subject, condition and model_id columns.",
            )
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    if min(getattr(args, "bootstraps", 0), getattr(args, "seed", 0)) < 0:
        cli.error("Use nonnegative bootstrap counts and seeds")
    out = args.out
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        cli.error("Choose a fresh output directory to avoid mixing results.")
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(out.absolute() / ".cache" / "numba"))
    os.environ.setdefault("MPLCONFIGDIR", str(out.absolute() / ".cache" / "matplotlib"))

    from .features import extract, extract_arrays
    from .correspondence import match_maps, pooled_sensitivity
    from .retention import retention
    from .stats import analyze
    from .plot import render
    from .tables import report

    info = {k: v for k, v in vars(args).items() if not isinstance(v, Path)}
    simulated = args.command == "demo"
    metadata = args.features.parent / "run.json" if hasattr(args, "features") else None
    if metadata and metadata.is_file():
        source_info = json.loads(metadata.read_text(encoding="utf-8"))
        simulated = source_info.get("synthetic", source_info.get("command") == "demo")
    info["synthetic"] = simulated
    info["python"] = platform.python_version()
    info["packages"] = {
        p: version(p)
        for p in (
            "numpy",
            "pandas",
            "scipy",
            "PyWavelets",
            "mne",
            "scikit-learn",
            "statsmodels",
            "matplotlib",
        )
    }
    info["legacy_map"] = bool(getattr(args, "legacy_map", None))
    (out / "run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    features = getattr(args, "features", out / "features")
    if args.command == "progression":
        from .progression import progression

        progression(features, out, draws=args.draws, seed=args.seed)
        return
    if args.command == "demo":
        from .demo import synthetic_recordings

        print("Generating synthetic EEG and fitting both MCCA stages...", flush=True)
        extract_arrays(synthetic_recordings(args.seed), features)
    elif args.command in ("run", "extract"):
        print("Reading EEG and fitting both MCCA stages...", flush=True)
        extract(args.qc, features)
    if args.command != "extract":
        print("Checking retention and fitting mixed models...", flush=True)
        retention(features, out / "retention", planned=getattr(args, "planned", None))
        options = dict(bootstraps=args.bootstraps, seed=args.seed)
        analyze(
            features, out / "models", legacy_map=getattr(args, "legacy_map", None), **options
        )
        print("Checking component correspondence...", flush=True)
        match_maps(features, out / "matching", leave_one_out=not args.skip_loo)
        if args.pooled:
            pooled_sensitivity(features, out / "models" / "pooled", **options)
        report(out / "models")
        if not args.no_figures:
            print("Rendering figures...", flush=True)
            render(features, out / "models", out / "figures", demo=simulated)
            if info["legacy_map"]:
                render(
                    features,
                    out / "models" / "legacy",
                    out / "figures" / "legacy",
                    demo=simulated,
                    historical=True,
                )
    print(f"Saved outputs to {out}")


if __name__ == "__main__":
    main()
