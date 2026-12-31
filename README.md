<div align="center">

# vr-gayageum-eeg

**EEG-Based Neural Signatures of Visuo-Haptic Integration in Virtual Reality**

[Min Jae Lee](https://github.com/leeminjae007), Joung Hoon Kim, Tack Woo, Seungjae Oh, Won Hee Lee

*Kyung Hee University*

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3274a0?style=flat-square&logo=python&logoColor=white)](environment.yml)
[![EEGLAB](https://img.shields.io/badge/MATLAB-EEGLAB-c65d31?style=flat-square)](matlab/)

[Overview](#overview) · [Quick start](#quick-start) · [Data access](#data-access) · [Citation](#citation)

<img src="assets/Figure3_r1_final.jpg" width="100%" alt="Thirty participants played the gayageum under Real+Prop, VR+Prop, VR+NoHaptic and VR+Vibration. Each condition began with a two-second baseline followed by 24 three-second trials with a cue one second after trial onset.">

</div>

## Overview

How do EEG responses change when people play a physical gayageum or a virtual one with different tactile cues? This study compares Real+Prop, VR+Prop, VR+NoHaptic and VR+Vibration using time–frequency analysis, two-stage MCCA and linear mixed-effects models.

## Quick start

Run the demo with synthetic EEG. No participant recordings or MATLAB installation are required.

```bash
git clone https://github.com/leeminjae007/vr-gayageum-eeg.git
cd vr-gayageum-eeg
conda env create -f environment.yml
conda activate vrhaptic
python -m vrhaptic demo --out runs/demo
```

The demo saves three example figures in `runs/demo/figures/`. For study recordings, follow the [EEGLAB preprocessing guide](matlab/README.md) and run `python -m vrhaptic run --qc data/qc --out runs/study`.

## Data access

To request anonymized EEG recordings, contact the corresponding author, **Won Hee Lee**, through the [AIMS Lab](https://sites.google.com/view/khu-aims/). Please describe the data you need and how you plan to use them. Access requires research team approval and compliance with institutional and ethical requirements.

## Citation

Min Jae Lee, Joung Hoon Kim, Tack Woo, Seungjae Oh, and Won Hee Lee. *EEG-Based Neural Signatures of Visuo-Haptic Integration in Virtual Reality*. Research manuscript. [Software citation](CITATION.cff).

The MCCA implementation follows [mvlearn](https://github.com/mvlearn/mvlearn). Its license and attribution are in [Third-party notices](THIRD_PARTY_NOTICES.md).
