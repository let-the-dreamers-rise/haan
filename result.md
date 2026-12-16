# Mozilla exp1: zero-calibration EEG BCI for ALS / locked-in communication

Run 2026-12-16 on Modal (1x NVIDIA A10G per job; int8 tests on the job's CPU). Code: `bci/` + `modal_app.py`, tables: `make_report.py`, raw numbers: `results/*.json`. Rerun: `modal run modal_app.py`, then `modal run modal_app.py --parts mi_eog`, then `python make_report.py`.

## Verdict

- **Win line met for the yes/no task and for P300, with one important correction.**
  - 2-class motor imagery (left vs right hand as yes/no): zero-calibration EEGNet 84.2 ± 6.0 % vs calibrated 82.6 ± 7.6 %. **But eye movements inflate this.** The 3 eye-movement (EOG) channels alone decode left vs right at 80.8 % zero-calibration, because the left/right arrow cue makes people look left or right. After regressing EOG out of the EEG (label-free), zero-calibration is still **81.2 ± 3.5 % vs calibrated 78.9 ± 5.5 %**. That is the number to quote: it is the honest one for a locked-in patient who cannot move their eyes.
  - P300 on the 8 ALS patients (BNCI2014_008, single flash, no averaging): zero-calibration EEGNet **AUC 0.806 ± 0.032 vs calibrated 0.871 ± 0.042**, balanced accuracy 72.6 vs 79.4 % (6.8 points behind; chance AUC 0.500, chance accuracy 50 %). Every one of the 8 patients is well above chance zero-calibration (worst AUC 0.768).
  - int8: static post-training int8 EEGNet is within 1 point of fp32 on average on every task (P300 AUC change under 0.01 for every patient). Worst single subject: -3.1 points (4-class). Model 13–14 KB.
- **Fail/limits, reported straight:**
  - 4-class motor imagery does not transfer as well: zero-calibration 60.5 % vs calibrated 69.5 % (-9.1); with Euclidean alignment 65.4 % (-4.1). Chance 25 %.
  - The pretrained foundation model (CBraMod) did **not** beat a small EEGNet: 78.7 % (2-class) and 54.1 % (4-class) zero-calibration. Pretraining clearly helps CBraMod itself (+9.6 points vs the same network from scratch, 2-class), and 54.1 % 4-class is close to the cross-subject number I recall the CBraMod paper reporting on this dataset (about 51 %; check the paper's table before citing). But at 75 MB fp32 / 22 MB int8 it is thousands of times larger than EEGNet (13–17 KB) for less accuracy. For a <$100 device, EEGNet-class models are the right choice today.
  - Character/selection accuracy for the P300 speller was not computed: moabb epochs do not carry the row/column flash codes. Only single-flash AUC and balanced accuracy are reported. Averaging over repetitions would raise them; that is not measured here.
  - int8 is smaller but not faster on a desktop CPU for a tiny model (EEGNet 1.5 ms fp32 vs 6.4 ms int8 per trial, 1 thread). The speed benefit would only show on an MCU without a float unit; not tested.

## Method

- **Zero calibration = leave-one-subject-out (LOSO):** train on all other subjects, test on the held-out subject with no labelled data from them. Calibrated baseline = train on the subject's own session T, test on session E (motor imagery) or on the first vs second chronological half of their epochs (P300). All methods are scored on the same test trials.
- **+EA (Euclidean alignment):** each subject is whitened with the mean covariance of their own *unlabelled* trials. No labels, but it needs a short unlabelled recording from the new user, so it is "zero-label" rather than strictly zero-data.
- Preprocessing. Motor imagery: 22 EEG channels, common average reference, 0.3–40 Hz, 0–4 s after cue, 200 Hz. P300: 1–24 Hz, 0–0.8 s after flash, 128 Hz. Units µV/100.
- Models. EEGNet-8,2: MI 300 epochs (calibrated) / 100 (LOSO), Adam lr 1e-3, batch 64, cosine; P300 100 / 30 epochs with class-weighted loss. CBraMod: official weights (HF weighting666/CBraMod), the repo's BCIC-IV-2a head, 30 epochs, AdamW (backbone 1e-4, head 5e-4, wd 0.05), bf16. Fixed epoch counts, chosen before the run; no test data is used for model selection or early stopping. xDAWN(4)+Riemann tangent space+logistic regression as a classic P300 baseline.
- Quantization: PyTorch FX static int8 (fbgemm, 512 calibration trials from the training set) for EEGNet; dynamic int8 on Linear layers for CBraMod. fp32 and int8 are both evaluated on CPU.
- EOG control: re-epoched with MNE to keep the 3 EOG channels; per subject/session least-squares regression of EOG out of EEG (label-free).
- Seeds: EEGNet 0, 1, 2 (reported = mean over seeds, then mean ± sd over subjects); CBraMod, quantization and xDAWN seed 0.
- Software: Python 3.11, torch 2.5.1, moabb 1.1.1, pyriemann 0.6, scikit-learn 1.5.2.
- Hardware and cost: Modal A10G, 3.06 GPU-hours of logged container time across 63 jobs (wall clock about 22 min for the main run, 4 min for the control). Estimated spend about $4–5 at Modal's A10G rate, plus image builds; not yet checked against the Modal billing page. One control run lost its connection when the laptop's network dropped and was rerun. No Kaggle notebook was made because the work ran on Modal.

# Full tables

## E1 motor imagery, 2-class (left vs right hand = yes/no)

Accuracy % on the held-out subject's session E (chance 50%). EEGNet = mean of seeds [0, 1, 2]; CBraMod = seed 0.

| Subject | EEGNet calibrated (own session T) | EEGNet zero-cal (LOSO) | EEGNet zero-cal + EA | CBraMod pretrained zero-cal | CBraMod no-pretrain zero-cal |
|---|---|---|---|---|---|
| S1 | 77.5 | 81.5 | 83.6 | 75.0 | 67.4 |
| S2 | 75.2 | 78.7 | 78.5 | 73.6 | 60.4 |
| S3 | 83.8 | 86.6 | 79.2 | 84.0 | 69.4 |
| S4 | 72.2 | 82.9 | 80.3 | 74.3 | 64.6 |
| S5 | 95.4 | 89.8 | 88.9 | 88.2 | 83.3 |
| S6 | 77.1 | 82.4 | 82.9 | 83.3 | 62.5 |
| S7 | 84.7 | 87.5 | 90.7 | 77.8 | 74.3 |
| S8 | 87.0 | 94.0 | 88.2 | 84.0 | 78.5 |
| S9 | 90.3 | 74.3 | 79.4 | 68.1 | 61.1 |
| **mean ± sd (acc %)** | **82.6 ± 7.6** | **84.2 ± 6.0** | **83.5 ± 4.7** | **78.7 ± 6.5** | **69.1 ± 8.1** |
| mean ± sd (AUC) | 0.897 ± 0.066 | 0.930 ± 0.040 | 0.926 ± 0.032 | 0.878 ± 0.055 | 0.778 ± 0.090 |

Subject-mean accuracy per EEGNet seed: within: 81.6, 82.0, 84.2; loso: 84.3, 84.5, 83.7; loso_ea: 83.8, 84.1, 82.6
Zero-cal minus calibrated EEGNet (points; negative = zero-cal worse): loso +1.6, loso_ea +0.9, loso_cbramod -3.9, loso_cbramod_scratch -13.5

## E1 control: eye-movement (EOG) confound, 2-class

2-class left/right, accuracy % on session E (chance 50%), mean of 3 seeds. Epoched directly with MNE so the 3 EOG channels are kept.

| Subject | eeg_within | eeg_loso | eog_only_within | eog_only_loso | eeg_eog_regressed_within | eeg_eog_regressed_loso |
|---|---|---|---|---|---|---|
| S1 | 76.2 | 77.5 | 71.5 | 76.2 | 78.0 | 77.3 |
| S2 | 73.8 | 78.5 | 65.3 | 66.4 | 70.8 | 78.0 |
| S3 | 82.6 | 83.3 | 61.1 | 55.1 | 84.0 | 85.2 |
| S4 | 75.7 | 84.0 | 62.5 | 75.9 | 74.1 | 76.2 |
| S5 | 97.0 | 90.3 | 98.6 | 95.4 | 78.9 | 81.7 |
| S6 | 71.8 | 82.2 | 73.6 | 75.2 | 72.7 | 82.6 |
| S7 | 87.0 | 90.7 | 95.4 | 96.3 | 82.9 | 83.3 |
| S8 | 86.1 | 92.1 | 94.0 | 91.0 | 81.9 | 85.9 |
| S9 | 81.7 | 74.5 | 96.5 | 95.4 | 87.0 | 80.8 |
| **mean ± sd** | **81.3 ± 8.0** | **83.7 ± 6.3** | **79.8 ± 16.0** | **80.8 ± 14.6** | **78.9 ± 5.5** | **81.2 ± 3.5** |

## E1 motor imagery, 4-class

Accuracy % on the held-out subject's session E (chance 25%). EEGNet = mean of seeds [0, 1, 2]; CBraMod = seed 0.

| Subject | EEGNet calibrated (own session T) | EEGNet zero-cal (LOSO) | EEGNet zero-cal + EA | CBraMod pretrained zero-cal | CBraMod no-pretrain zero-cal |
|---|---|---|---|---|---|
| S1 | 80.4 | 73.3 | 77.3 | 55.6 | n/a |
| S2 | 61.1 | 51.3 | 48.0 | 43.8 | n/a |
| S3 | 85.3 | 79.9 | 79.7 | 68.4 | n/a |
| S4 | 57.2 | 55.6 | 55.4 | 44.4 | n/a |
| S5 | 69.6 | 50.6 | 59.5 | 52.8 | n/a |
| S6 | 58.1 | 41.7 | 58.6 | 50.7 | n/a |
| S7 | 63.9 | 68.8 | 76.9 | 62.2 | n/a |
| S8 | 71.8 | 67.6 | 73.7 | 53.8 | n/a |
| S9 | 78.5 | 55.6 | 59.7 | 55.6 | n/a |
| **mean ± sd (acc %)** | **69.5 ± 10.2** | **60.5 ± 12.5** | **65.4 ± 11.5** | **54.1 ± 7.8** | **n/a** |
| mean ± sd (AUC) | 0.894 ± 0.061 | 0.864 ± 0.069 | 0.883 ± 0.068 | 0.809 ± 0.065 | n/a |

Subject-mean accuracy per EEGNet seed: within: 71.8, 67.9, 68.9; loso: 59.9, 60.9, 60.6; loso_ea: 64.9, 65.4, 66.0
Zero-cal minus calibrated EEGNet (points; negative = zero-cal worse): loso -9.1, loso_ea -4.1, loso_cbramod -15.4

## E2 P300, BNCI2014_008 (8 ALS patients)

Single-epoch target vs non-target, test = second (chronological) half of each subject's epochs. Cell = AUC / balanced acc %. Chance: AUC 0.500, bal-acc 50%.

| Subject | n test (target %) | xDAWN+Riemann calibrated | xDAWN+Riemann zero-cal | EEGNet calibrated | EEGNet zero-cal | EEGNet zero-cal + EA |
|---|---|---|---|---|---|---|
| S1 | 2100 (17%) | 0.825 / 74.3 | 0.769 / 69.7 | 0.820 / 75.0 | 0.768 / 69.4 | 0.784 / 72.9 |
| S2 | 2100 (17%) | 0.789 / 71.2 | 0.730 / 65.7 | 0.834 / 74.4 | 0.770 / 70.3 | 0.775 / 69.9 |
| S3 | 2100 (17%) | 0.893 / 80.7 | 0.844 / 75.4 | 0.882 / 80.1 | 0.844 / 75.5 | 0.843 / 75.2 |
| S4 | 2100 (17%) | 0.836 / 76.1 | 0.834 / 75.3 | 0.857 / 78.1 | 0.837 / 75.6 | 0.836 / 75.8 |
| S5 | 2100 (17%) | 0.845 / 77.3 | 0.789 / 72.6 | 0.854 / 77.9 | 0.801 / 71.5 | 0.807 / 73.6 |
| S6 | 2100 (17%) | 0.848 / 77.3 | 0.745 / 68.9 | 0.880 / 79.9 | 0.777 / 70.6 | 0.756 / 68.9 |
| S7 | 2100 (17%) | 0.852 / 76.8 | 0.776 / 71.2 | 0.888 / 80.9 | 0.816 / 72.9 | 0.810 / 73.7 |
| S8 | 2100 (17%) | 0.946 / 87.9 | 0.801 / 71.5 | 0.955 / 88.7 | 0.836 / 74.6 | 0.786 / 70.2 |
| **mean ± sd** | | **0.854 ± 0.047** / 77.7 ± 4.9 | **0.786 ± 0.040** / 71.3 ± 3.3 | **0.871 ± 0.042** / 79.4 ± 4.4 | **0.806 ± 0.032** / 72.6 ± 2.4 | **0.800 ± 0.030** / 72.5 ± 2.6 |

## E2 P300, BNCI2014_009 (10 healthy)

Single-epoch target vs non-target, test = second (chronological) half of each subject's epochs. Cell = AUC / balanced acc %. Chance: AUC 0.500, bal-acc 50%.

| Subject | n test (target %) | xDAWN+Riemann calibrated | xDAWN+Riemann zero-cal | EEGNet calibrated | EEGNet zero-cal | EEGNet zero-cal + EA |
|---|---|---|---|---|---|---|
| S1 | 864 (17%) | 0.954 / 87.8 | 0.828 / 71.5 | 0.932 / 86.4 | 0.853 / 75.5 | 0.830 / 73.7 |
| S2 | 864 (17%) | 0.966 / 89.5 | 0.915 / 82.1 | 0.942 / 86.9 | 0.922 / 84.4 | 0.933 / 85.8 |
| S3 | 864 (17%) | 0.878 / 75.8 | 0.911 / 84.4 | 0.887 / 80.2 | 0.932 / 84.5 | 0.936 / 86.6 |
| S4 | 864 (17%) | 0.959 / 87.8 | 0.890 / 79.9 | 0.938 / 87.4 | 0.901 / 80.4 | 0.929 / 84.5 |
| S5 | 864 (17%) | 0.948 / 85.5 | 0.921 / 83.4 | 0.952 / 88.4 | 0.931 / 84.7 | 0.940 / 86.4 |
| S6 | 864 (17%) | 0.920 / 83.2 | 0.820 / 65.8 | 0.908 / 83.2 | 0.871 / 76.3 | 0.871 / 78.1 |
| S7 | 864 (17%) | 0.887 / 81.9 | 0.811 / 66.0 | 0.922 / 83.4 | 0.864 / 73.2 | 0.855 / 72.1 |
| S8 | 864 (17%) | 0.883 / 81.1 | 0.795 / 68.5 | 0.875 / 77.8 | 0.816 / 73.8 | 0.820 / 73.2 |
| S9 | 864 (17%) | 0.962 / 86.8 | 0.921 / 84.9 | 0.966 / 89.5 | 0.956 / 88.5 | 0.941 / 86.1 |
| S10 | 864 (17%) | 0.969 / 89.6 | 0.922 / 84.5 | 0.963 / 90.3 | 0.941 / 86.2 | 0.926 / 85.5 |
| **mean ± sd** | | **0.933 ± 0.037** / 84.9 ± 4.4 | **0.873 ± 0.053** / 77.1 ± 8.1 | **0.928 ± 0.031** / 85.4 ± 4.1 | **0.898 ± 0.045** / 80.8 ± 5.6 | **0.898 ± 0.049** / 81.2 ± 6.2 |

## E3 int8 quantization

Post-training int8 on CPU, seed 0, every held-out subject. Metric: accuracy % (MI) or AUC (P300).

| Model | Method | fp32 | int8 | int8 - fp32 (mean, worst subject) | fp32 KB | int8 KB | fp32 ms | int8 ms (1 CPU thread, 1 trial) |
|---|---|---|---|---|---|---|---|---|
| MI 2-class EEGNet zero-cal | static PTQ int8 | 84.3 ± 5.4 | 85.2 ± 6.0 | +0.85, -0.69 | 17.1 | 13.2 | 1.45 | 6.39 |
| MI 2-class EEGNet zero-cal+EA | static PTQ int8 | 83.8 ± 4.9 | 84.4 ± 4.8 | +0.62, -0.69 | 17.1 | 13.2 | 1.63 | 6.41 |
| MI 4-class EEGNet zero-cal | static PTQ int8 | 59.9 ± 12.8 | 59.1 ± 12.2 | -0.81, -3.12 | 20.3 | 13.9 | 1.40 | 6.01 |
| MI 4-class EEGNet zero-cal+EA | static PTQ int8 | 64.9 ± 11.8 | 64.7 ± 12.0 | -0.27, -1.39 | 20.3 | 13.9 | 1.39 | 6.02 |
| MI 2-class CBraMod zero-cal | dynamic PTQ int8 | 78.7 ± 6.5 | 78.7 ± 6.3 | +0.00, -1.39 | 74780.1 | 21771.6 | 20.15 | 14.74 |
| MI 4-class CBraMod zero-cal | dynamic PTQ int8 | 54.1 ± 7.8 | 53.7 ± 8.0 | -0.42, -1.39 | 74781.7 | 21772.0 | 19.01 | 13.79 |
| P300 ALS EEGNet zero-cal | static PTQ int8 | 0.805 ± 0.033 | 0.804 ± 0.034 | -0.00, -0.01 | 11.8 | 11.9 | 0.37 | 0.66 |
| P300 BNCI2014_009 EEGNet zero-cal | static PTQ int8 | 0.899 ± 0.046 | 0.898 ± 0.047 | -0.00, -0.00 | 12.3 | 12.0 | 0.38 | 0.78 |

## Runtime

mi2_cbramod: 9 jobs, 0.32 GPU-h (max job 2.1 min)
mi2_eegnet: 9 jobs, 0.42 GPU-h (max job 3.0 min)
mi2_eog_control: 9 jobs, 0.51 GPU-h (max job 3.5 min)
mi4_cbramod: 9 jobs, 0.32 GPU-h (max job 2.2 min)
mi4_eegnet: 9 jobs, 0.82 GPU-h (max job 5.8 min)
p300_BNCI2014_008: 8 jobs, 0.42 GPU-h (max job 3.6 min)
p300_BNCI2014_009: 10 jobs, 0.26 GPU-h (max job 1.8 min)
TOTAL GPU container time: 3.06 h

## Job errors

none
