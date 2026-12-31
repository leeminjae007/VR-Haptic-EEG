<div align="center">

# vr-gayageum-eeg

**EEG-Based Neural Signatures of Visuo-Haptic Integration in Virtual Reality**

[Min Jae Lee](https://github.com/leeminjae007), Joung Hoon Kim, Tack Woo, Seungjae Oh, Won Hee Lee

*Kyung Hee University*

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3274a0?style=flat-square&logo=python&logoColor=white)](environment.yml)
[![EEGLAB](https://img.shields.io/badge/MATLAB-EEGLAB-c65d31?style=flat-square)](matlab/)
[![MCCA](https://img.shields.io/badge/MCCA-two%20stages-13786c?style=flat-square)](vrhaptic/mcca.py)
[![Statistics](https://img.shields.io/badge/Statistics-REML%20%2B%20BH-5266aa?style=flat-square)](vrhaptic/stats.py)

[Quick start](#quick-start) · [Preprocessing](matlab/README.md) · [Analysis guide](docs/analysis.md) · [Data access](#data-access) · [Citation](#citation)

<img src="assets/Figure3_r1_final.jpg" width="100%" alt="Thirty participants played the gayageum under Real+Prop, VR+Prop, VR+NoHaptic and VR+Vibration. Each condition began with a two-second baseline followed by 24 three-second trials with a cue one second after trial onset.">

</div>

## Overview

How do EEG responses change when a musician plucks a physical gayageum or plays a virtual one with different tactile cues? This repository contains the analysis code for a four-condition study of **visuo-haptic integration**. It starts with continuous EEG, estimates shared time–frequency patterns across trials and participants, and tests group-level differences in component scores.

| Stage | What the code does |
| --- | --- |
| [Preprocessing and QC](matlab/) | Convert DSI exports, clean recordings in EEGLAB and summarize artifact rejection and recording losses. |
| [Time–frequency analysis](vrhaptic/features.py) | Normalize 24 trials to the same pre-task reference within each recording. |
| [Two-stage MCCA](vrhaptic/mcca.py) | Fit trials jointly, reconstruct channel maps and fit participants jointly within each condition. |
| [Statistics](vrhaptic/stats.py) | Estimate mixed-effects contrasts, confidence intervals and Cohen’s *d*. Adjust 90 tests together. |
| [Stability](vrhaptic/correspondence.py) | Match maps across conditions and repeat the matching after omitting one participant at a time. |
| [Tables](vrhaptic/tables.py) and [figures](vrhaptic/plot.py) | Generate compact summaries, time–frequency panels and five-band boxplots for each component. |

## Quick start

```bash
git clone https://github.com/leeminjae007/vr-gayageum-eeg.git
cd vr-gayageum-eeg
conda env create -f environment.yml
conda activate vrhaptic
python -m vrhaptic demo --out runs/demo
```

Run commands from the repository root. With an existing Python 3.13 environment, install the dependencies using `python -m pip install -r requirements.txt`. The demonstration needs no recordings or MATLAB installation. It generates artificial waveforms for eight simulated participants, runs both MCCA stages and writes three labeled example figures to `runs/demo/figures/`. Its effect sizes and *p* values have no scientific interpretation.

To check the installation or see the available commands, run

```bash
python -m unittest discover -s tests -v
python -m vrhaptic --help
```

## Analyze recordings

Place approved, quality-controlled EEGLAB files in `data/qc/`. Keep each external `.fdt` beside its `.set` file. Use one stable, nonidentifying participant alias across all conditions. For example, `subject_PX_2_8.set` belongs to the VR+Prop block of participant PX. The [preprocessing guide](matlab/README.md) covers the raw conversion, the reconstructed MATLAB pipeline and the original log-based exclusion rules.

| File suffix | Condition | Visible instrument | Feedback during a pluck |
| --- | --- | --- | --- |
| `_1_8.set` | Real+Prop | Physical | Physical string contact |
| `_2_8.set` | VR+Prop | Virtual | Physical string contact |
| `_3_8.set` | VR+NoHaptic | Virtual | No tactile cue |
| `_4_8.set` | VR+Vibration | Virtual | Vibrotactile glove |

```bash
python -m vrhaptic run --qc data/qc --out runs/study --planned 30
```

The study included 30 participants and retained 74 recordings after preprocessing and QC. Use `--planned` only when the number recruited is known. Choose a fresh output folder for each run.

**Reproduction note.** The default analysis keeps recording IDs paired with their scores and includes the covariance between fitted coefficients. An earlier workflow used different grouping labels and a diagonal approximation. See [analysis versions](docs/analysis.md#analysis-versions) before comparing statistical tables. The [validation notes](docs/analysis.md#validation) distinguish the stages checked against archived outputs from the reconstructed preprocessing step.

## Results on disk

| Output under the run folder | Contents |
| --- | --- |
| `features/` | Condition-specific maps, loadings, subject scores and trial summaries |
| `models/full/` | Model diagnostics, fixed effects, 90 contrasts and a 15 × 6 summary |
| `models/early/` and `models/late/` | Trials 1–12 and 13–24 using the full-recording projections |
| `models/complete/` and `models/sensor/` | Complete-case comparisons and a sensor-level sensitivity analysis |
| `models/comparison.csv` | Changes in contrast direction and significance across analyses |
| `matching/` and `retention/` | Component correspondence, participant overlap and matched retention rates |
| `figures/` | Three 300 dpi figures with individual observations and adjusted significance markers |

See the [analysis guide](docs/analysis.md) for pooled MCCA, trial progression, input shapes, correction families and inference limits.

## Data access

The EEG recordings, participant identifiers and individual scores are excluded from this repository. To request anonymized data, contact the corresponding author, **Won Hee Lee**, via the [AIMS Lab](https://sites.google.com/view/khu-aims/). Describe the intended analysis and requested data. Access requires research team approval and compliance with applicable institutional and ethical requirements. Do not post participant information in issues or pull requests.

## Citation

Min Jae Lee, Joung Hoon Kim, Tack Woo, Seungjae Oh, and Won Hee Lee. *EEG-Based Neural Signatures of Visuo-Haptic Integration in Virtual Reality*. Research manuscript. [Software citation](CITATION.cff).

The MCCA implementation follows [mvlearn](https://github.com/mvlearn/mvlearn). Its license and attribution are in [Third-party notices](THIRD_PARTY_NOTICES.md).
