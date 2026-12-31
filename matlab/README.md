# From DSI recordings to quality-controlled EEG

**Starting with approved, post-QC EEGLAB files?** Go directly to the [Python analysis](../README.md). The conversion and QC scripts here implement the study notebooks. The MATLAB script reconstructs the described processing stages. The archived SET histories record the EEGLAB version only, so they do not recover all plugin settings or the original ICA initialization. Use the archived post-QC files for comparisons with study outputs.

Run all commands from the repository root. Keep inputs, logs and participant-level outputs private. Use the same nonidentifying alias in every condition, retaining leading zeros.

## 1. Convert the acquisition export

Use the project Python environment with the optional EEGLAB writer.

```bash
python -m pip install eeglabio==0.1.4
python matlab/convert.py data/raw/session.csv data/converted --subject PX --condition 1_8
```

Choose one original task-8 export per participant and condition. The acquisition notebook selected filenames ending in `_5_test[0-2]_8.csv` and ignored duplicate copies. Here the caller supplies that file and the corresponding condition explicitly.

| Code | Condition |
| --- | --- |
| `1_8` | Real+Prop |
| `2_8` | VR+Prop |
| `3_8` | VR+NoHaptic |
| `4_8` | VR+Vibration |

The headerless CSV uses four metadata fields (device, report, EEG marker, timestamp), 21 EEG channels in [acquisition order](convert.py), and a final label. The batch exporter reversed the rows to obtain chronological samples at 300 Hz. It passed numeric samples to MNE unchanged, which interprets them as volts, and used the standard 10–20 montage. Check the sample order and amplitude units before adapting this conversion to other devices or exports.

## 2. Preprocess in EEGLAB

The retained study files identify EEGLAB 2025.0.0. Install [EEGLAB](https://sccn.ucsd.edu/eeglab/) with [CleanLine](https://github.com/sccn/cleanline), [FIRfilt](https://github.com/widmann/firfilt), [clean_rawdata](https://github.com/sccn/clean_rawdata) and [ICLabel](https://github.com/sccn/ICLabel). In MATLAB, add the EEGLAB root to your path before running the following example.

```matlab
eeglab nogui
addpath('matlab')
classes = ["Muscle", "Eye", "Line Noise", "Channel Noise"];
preprocess_eeg("data/converted", "data/processed", classes)
```

[preprocess_eeg.m](preprocess_eeg.m) drops A1 and A2, applies CleanLine at 60 Hz (2 Hz bandwidth), filters at 0.5–50 Hz, and screens channels for flat lines, poor correlation and line noise (5 s, 0.8 and 4 SD). Extended ICA runs on a temporary ASR-cleaned copy. The script flags components with a selected ICLabel class probability of at least 0.70. Following the order in the preprocessing logs, it restores missing channels by spherical interpolation, re-references to the channel average, removes the flagged components from continuous EEG and runs final ASR while preserving sample count. All three cleaning passes use the plugin's high-pass filter.

The example class list and plugin defaults are reconstruction choices. To supply verified options, pass the selected classes and two cell arrays of [clean_artifacts](https://github.com/sccn/clean_rawdata/blob/master/clean_artifacts.m) name–value pairs as arguments 3–5. The script controls channel rejection and time-window preservation separately. Record plugin versions and options for each run. This MATLAB reconstruction has not been run against the study recordings.

## 3. Screen recordings and summarize losses

If the original preprocessing logs and SET/FDT pairs are available, run this step directly on their directory. For each alias and condition the directory should contain matching files, for example `subject_PX_1_8_log.txt`, `subject_PX_1_8.set`, and `subject_PX_1_8.fdt`.

```bash
python matlab/qc.py data/processed runs/qc --planned 30 --copy-to data/qc
```

The script applies three checks in order. Each log contributes at most one exclusion.

| Decision | First failed check |
| --- | --- |
| `channel` | At least 9 of 19 scalp channels removed |
| `initial` | First logged `Keeping` percentage ≤ 7% |
| `final` | Last logged `Keeping` percentage ≤ 20% |

These percentages refer to the processing diagnostics printed by the plugin. They do not measure the duration of the saved continuous recording. The notebook used zero for the channel count when no removal line appeared. Missing retention diagnostics are flagged as `unscored` for review. Missing ICA counts are left blank.

With the original 104 task-8 logs, the checks excluded 6, 0 and 24 recordings, respectively. The remaining 74 recordings had 255 of 1,277 independent components removed.

- `records.csv` contains the alias, condition, channel count, both percentages, total and removed ICs, and the recording decision.
- `summary.csv` groups counts by condition. Means, sample SDs and IC-removal quartiles use retained recordings with the corresponding metric. The optional `--planned` argument reports the gap between the planned count and available logs without inferring individual causes.
- `--copy-to` is optional. It creates a new directory containing only the passing `.set` and `.fdt` pairs. Omit it for a report from logs alone.
