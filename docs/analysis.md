# Analysis guide

[Repository overview](../README.md) · [Preprocessing and QC](../matlab/README.md)

## Recording contract

Each input is a continuous EEGLAB recording with **19 EEG channels at 300 Hz** in the same order. MNE loads amplitudes in volts. Supply a block beginning at the pre-task reference, with 24 complete three-second trials after the reference. The reader ignores a trailing partial trial and rejects an extra complete trial. It does not locate cues or repair time shifts. Verify timing before processing other exports.

The workflow extracts features once and reuses them for several analyses. With QC-passed data in `data/qc`, the following commands run the two stages separately.

```bash
python -m vrhaptic extract --qc data/qc --out runs/extraction
python -m vrhaptic analyze --features runs/extraction/features --out runs/inference --planned 30 --pooled
```

Each run saves software versions, numerical settings and the random seed in `run.json`. Intermediate files include individual scores, reconstructions and spatial filters. Treat the entire run directory as controlled research data.

## From EEG to component scores

1. **Time reference.** The original MNE crop includes both endpoints of the 0–2 s baseline. At 300 Hz this gives 601 samples. Sample 600 is also the start of trial 1. Each trial has 900 samples, with the cue at 1 s. This detail preserves the reference implementation.
2. **ERSP.** Apply a complex Morlet CWT (`cmor1.0-1.0`) separately to the reference and each trial at integer frequencies from 1 to 50 Hz. Divide squared coefficient magnitudes by the channel- and frequency-specific mean reference power plus `1e-10`, then take ten times the base-10 logarithm. Fourier resampling reduces 900 time points to 30. Each trial is a 1,500 × 19 matrix with time varying fastest.
3. **Within participants.** The 24 centered trials are views of a single MCCA fit. Retain the full 19-dimensional trial basis and extract three components. Regress the average ERSP onto the average trial scores by least squares and reconstruct the 19-channel representation.
4. **Across participants.** Fit the participant reconstructions jointly within each condition. Use rank-five view bases, Ledoit–Wolf shrinkage for the diagonal covariance blocks and three output components. The implementation uses a dense SVD on the small channel matrices. Each component is oriented so the largest absolute entry in the common score is positive.
5. **Band scores.** Average over time and the inclusive bins below. The legacy field name `mean_power` stores a signed projection score. The pre-projection sensor summary `sensor_dB` is in dB. Keep these quantities distinct when interpreting direction or magnitude.

| Band | Integer bins used by the scripts |
| --- | --- |
| Delta | 1–4 Hz |
| Theta | 4–7 Hz |
| Alpha | 8–12 Hz |
| Beta | 13–30 Hz |
| Gamma | 31–50 Hz |

The 4 Hz bin contributes to both delta and theta. See [design.py](../vrhaptic/design.py) for exact boundaries.

### Files produced by extraction

- `scores.csv` has one row per subject, condition, component and frequency band.
- `trial_scores.csv` has one row per subject, condition, band and trial, with three component scores and one sensor summary.
- Each `*_MCCA.npz` contains subject aliases, reconstructed arrays `X_reconstructed` (n × 1500 × 19), scores `P` (n × 1500 × 3) and weights `W` (n × 19 × 3). Read with `allow_pickle=False`.

## Group comparisons

Each component and band has a separate REML model with condition as the fixed effect, Real+Prop as the reference, and a participant random intercept. All available observations contribute. Each model reports the participant variance and residual variance on the response scale. Check convergence, covariance method and warnings in `models.csv`, especially for near-zero variance fits.

The pairwise estimate is the fitted mean of condition A minus B. Its standard error uses the full fixed-effect covariance, √(cᵀVc). Tests are two-sided Wald z-tests. The fixed-effect and contrast confidence bounds are pointwise 95% Wald intervals. If the observed-information covariance is invalid, the default code uses conditional GLS at the fitted variances and records that choice. Powell is the first optimizer, with BFGS as a convergence fallback.

Cohen’s *d* uses the difference between the two observed means divided by the pooled within-condition SD, weighting the two sample variances by their respective degrees of freedom. It can differ in direction from a fitted contrast in unbalanced data. The percentile interval resamples participants, carrying all their available conditions together. The study setting is 10,000 draws with seed 20261204. Invalid replicates are excluded and `n_bootstrap` counts valid draws. Use `--bootstraps 0` to skip these intervals.

- `fixed_effects.csv` gives unadjusted coefficient tests.
- `contrasts.csv` gives raw and adjusted *p* values. Each family uses Benjamini–Hochberg once on all unrounded two-sided *p* values. The decision rule is adjusted *p* ≤ .05.
- `summary.csv` displays adjusted *p* with signed *d* in parentheses. Consult full precision in `contrasts.csv` when a rounded value falls on a threshold.
- Figure markers use adjusted *p* ≤ .05, < .01 and < .001 for one, two and three stars. Boxes span the interquartile range, center lines indicate medians, whiskers extend to the last observation within 1.5 IQR, and points show participant means.

## Sensitivity analyses

| Folder or option | Calculation | BH family |
| --- | --- | --- |
| `full` | All retained blocks, 24 trials per block | 90 |
| `early`, `late` | Trials 1–12 and 13–24 with the same reconstruction, centering and group weights | 90 per half |
| `complete` | Refit the mixed models with participants retained in all four conditions, using their existing scores | 90 |
| `sensor` | Average pre-MCCA ERSP across channels, time and each band | 30 |
| `--pooled` | Fit one group MCCA over all participant–condition reconstructions | 90 |

A change in significance between halves does not test an interaction. The complete-case model is skipped with fewer than three complete participants. The pooled check finds one global permutation maximizing mean absolute map correlation over conditions, then uses one orientation per component anchored to Real+Prop.

For optional checks of **late minus early change**, run

```bash
python -m vrhaptic progression --features runs/extraction/features --out runs/progression
```

This separate analysis estimates overall change and differences in change across the four conditions. The change-score LMM and participant-level wild bootstrap (99,999 draws by default) each correct 40 tests across four measures and five frequency bands. The within-condition paired tests form a separate family of 80. These checks cannot disentangle condition effects from fixed presentation order.

## Matching and retention

For each of six condition pairs, correlate all nine combinations of group-average maps. Rank the six permutations by the sum of absolute Pearson correlations. Retain the signed correlations and the gap in mean absolute correlation to the runner-up. For each omitted participant, refit the affected group models and rerun matching only for pairs containing at least one changed fit. The study has 148 affected pair comparisons. Ties are flagged. Use `--skip-loo` to omit the refits.

Matching evaluates the reproducibility of ordering. Absolute correlation cannot establish a shared sign or scale, and separately fitted components may have opposite orientations. The scores are estimated using the same data later summarized in the models. Interpret the group contrasts conditional on those fits. No held-out classifier is trained.

Retention reports use a matched four-indicator vector per participant. Participants missing from all conditions contribute zero to both terms of Cochran’s Q. If `--planned` is provided, the summary also counts noncontributors. The check cannot determine whether participant characteristics influenced missingness.

## Analysis versions

The default pipeline carries the same participant alias from the EEG file to each score. Earlier scripts assigned labels from a separate enumeration and combined nonreference coefficient errors without the covariance term. Those choices can change fitted results. The optional historical path exists solely for comparing earlier tables. It does not modify the default results.

An authorized researcher with the original, consistently pseudonymized mapping can use

```bash
python -m vrhaptic analyze --features runs/extraction/features --out runs/audit --legacy-map private/labels.csv
```

The external mapping requires columns `subject,condition,model_id` with one row per retained recording. It is excluded from version control. Output under `models/legacy/` uses the historical grouping and diagonal-only contrast errors. Replay repeats the documented Powell refits for Component 1 alpha and Component 2 theta and retries other failed full fits. Historical half models retain and flag nonconverged fits for audit. Check `models.csv` before using these files. The separate `figures/legacy/` panels identify the historical replay. Numerical differences in optimizers, SVD or input precision can affect near-boundary estimates.

## Validation

Validation against the archived post-QC run covered 74 recordings, 1,110 component-band scores and 8,880 trial-band rows. Maximum absolute differences were below 1e-12 for both score tables in the reference Python environment. The QC rules reproduced the decisions for all 104 available task logs. Synthetic checks exercise conversion, feature ordering, projections, participant matching, bootstrapping and multiple-testing families. No participant-level validation files are distributed.

The MATLAB preprocessing step is a reconstruction. See [what is known about the original settings](../matlab/README.md) before attempting to regenerate post-QC files from raw recordings.
