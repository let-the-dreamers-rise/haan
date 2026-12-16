# Mozilla exp2: label-free adaptation, real selections, and an on-device pipeline

Run 2026-12-17 on Modal (one A10G per job; ONNX checks on the job's CPU). Same seeds (0, 1, 2), same hyperparameters and the same LOSO protocol as exp1. No test labels are used anywhere. Code: `bci/als.py, adapt.py, speller.py, export.py, exp2.py`, `modal_app2.py`, `collect2.py`, `make_report2.py`; raw numbers in `results2/*.json`.

## Verdict

- **E5, the headline: zero-calibration yes/no works for the 8 ALS patients.** Accuracy is 94.0 % after 4 flashes per option (10 s per answer, including the dataset's own 8 s pause) and 98.2 % after 10 flashes (13 s). Calibrated is 96.7 % and 99.3 %. The best information rate is 4.5 bits/min zero-calibration vs 5.2 calibrated. The full 6x6 speller, zero-calibration, reaches 84.8 % characters correct at 10 repetitions (calibrated 95.8 %), best 9.1 bits/min (calibrated 11.8).
- **E4: label-free adaptation does not close the ALS P300 gap.** AdaBN, AdaBN+InfoMax, online Euclidean alignment and EA+AdaBN all stay at AUC 0.797–0.805 vs 0.805 zero-cal and 0.870 calibrated, even after 2,100 unlabelled flashes (8.8 min). What does close it is labels: fine-tuning the zero-cal model on the first n LABELLED flashes gives 0.830 after 400 (1.7 min) and 0.865 after 2,100. The honest design is to start at zero calibration and improve from the answers the person confirms; it cannot be done silently.
- **E4, motor imagery is different.** 4-class (eye signals regressed out): online EA from just 20 unlabelled trials lifts zero-cal 59.3 % to 62.8 %. After 288 trials it reaches 63.5 %, which is 94 % of the gap to calibrated (63.7 %). 2-class: zero-cal (81.2 %) is already above calibrated (78.9 %); adaptation adds at most +0.7.
- **E7: the causal online pipeline matches exp1 and runs end to end on raw signal.** Zero-cal AUC with the causal filter P is 0.805 (exp1 offline: 0.806). Per patient:
  - ONNX fp32 matches PyTorch to within 1.7e-6.
  - On each 90 s verbatim raw segment, a plain-numpy re-implementation of the browser pipeline (hand-written biquad filter, then onnxruntime), reading only the shipped .bin/.json files, matches the training pipeline to within 1.1e-6. Demo-segment AUC is 0.754–0.835.
  - int8 QDQ ONNX AUC is within 0.003 of fp32.
  - The model is 453k MACs and 1,330 parameters (1.3 KB int8 weights, 13 KB peak int8 activations). That is about 14–28 ms per flash on a 64 MHz Cortex-M4 (estimate), against a flash every 250 ms.
- `demo_assets.zip` is 5.6 MB: 8 per-patient zero-cal models (fp32 + int8), 8 verbatim 90 s raw segments with events and row/column codes, and `manifest.json` with CC BY-NC-ND attribution.

## Limits

- Yes/no is simulated inside the 6x6 paradigm: the attended row vs each other row of the same character, from flashes recorded with a 1-in-6 target rate. A real 2-option interface has a 1-in-2 target rate, which usually gives a smaller P300; this needs a live test.
- 17 test characters per patient: character accuracy moves in steps of about 6 % per patient.
- Seconds per selection include the dataset's own 8 s pause between characters. A shorter pause raises bits/min; no other timing was simulated.
- The 8 patients are one dataset and one lab. MI results are healthy volunteers.
- Online EA hurts P300 slightly (-0.007 AUC); InfoMax uses the training class prior (1/6 targets), not the patient's labels.
- Cortex-M timing is an estimate from MACs; nothing has run on a microcontroller yet.

## Cost

exp2: 1.70 GPU-hours logged in the final run plus about 0.3 h of smoke tests and data prep, about $2–3 at Modal's A10G rate. exp1 + exp2 together: roughly $7–8, not yet checked against the Modal billing page.

# Full tables

## E4a Label-free adaptation, ALS P300 (8 patients, single-flash AUC)

Stream = the patient's first half (unlabelled, chronological); score = second half, never adapted on. Mean ± sd over patients of the 3-seed mean.



| unlabelled trials n | minutes of use | zero-cal, no adaptation | +AdaBN | +AdaBN+InfoMax | +online EA | +online EA+AdaBN | REFERENCE: fine-tune with n LABELLED trials |
|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 0.805 ± 0.033 | n/a | n/a | n/a | n/a | n/a |
| 20 | 0.1 | 0.805 ± 0.033 | 0.803 ± 0.031 | 0.803 ± 0.031 | 0.795 ± 0.039 | 0.795 ± 0.038 | 0.809 ± 0.035 |
| 50 | 0.2 | 0.805 ± 0.033 | 0.803 ± 0.032 | 0.803 ± 0.032 | 0.797 ± 0.038 | 0.798 ± 0.038 | 0.813 ± 0.034 |
| 100 | 0.4 | 0.805 ± 0.033 | 0.804 ± 0.033 | 0.804 ± 0.033 | 0.797 ± 0.040 | 0.798 ± 0.040 | 0.817 ± 0.035 |
| 200 | 0.8 | 0.805 ± 0.033 | 0.804 ± 0.034 | 0.804 ± 0.034 | 0.797 ± 0.040 | 0.797 ± 0.041 | 0.825 ± 0.035 |
| 400 | 1.7 | 0.805 ± 0.033 | 0.805 ± 0.033 | 0.805 ± 0.033 | 0.797 ± 0.039 | 0.798 ± 0.039 | 0.830 ± 0.039 |
| 1000 | 4.2 | 0.805 ± 0.033 | 0.804 ± 0.033 | 0.804 ± 0.034 | 0.796 ± 0.038 | 0.797 ± 0.038 | 0.847 ± 0.041 |
| 2100 | 8.8 | 0.805 ± 0.033 | 0.804 ± 0.032 | 0.803 ± 0.035 | 0.798 ± 0.035 | 0.799 ± 0.035 | 0.865 ± 0.040 |
| calibrated (all labelled) | | **0.870 ± 0.041** | | | | | |

Share of the zero-cal -> calibrated gap closed without labels at n = 2100: +AdaBN: -1%, +AdaBN+InfoMax: -3%, +online EA: -11%, +online EA+AdaBN: -9%



AUC on the test half; adaptation used the first half (n = 2100) without labels.

| Patient | zero-cal | +EA+AdaBN | +AdaBN+InfoMax | calibrated |
|---|---|---|---|---|
| S1 | 0.773 | 0.787 | 0.772 | 0.822 |
| S2 | 0.762 | 0.763 | 0.755 | 0.831 |
| S3 | 0.849 | 0.847 | 0.851 | 0.884 |
| S4 | 0.832 | 0.840 | 0.836 | 0.856 |
| S5 | 0.807 | 0.812 | 0.814 | 0.848 |
| S6 | 0.770 | 0.753 | 0.767 | 0.873 |
| S7 | 0.815 | 0.815 | 0.799 | 0.898 |
| S8 | 0.830 | 0.774 | 0.829 | 0.950 |

## E5 Yes/no and 6x6 speller on the 8 ALS patients

Timing from the recordings: flash every 0.25 s, 8.0 s between selections (the dataset's own pause). Test = the 17 characters fully inside each patient's held-out second half. Yes/no = attended row (or column) vs each other row (column) of the same character, summing k flashes each; 6x6 = argmax row x argmax column. ITR = Wolpaw bits/min.

**Yes/no (2 choices)**, accuracy % (chance 50.0%) / bits per min, mean over 8 patients

| k flashes per option | s per selection | zero-cal | zero-cal+EA+AdaBN | zero-cal+AdaBN+InfoMax | calibrated |
|---|---|---|---|---|---|
| 1 | 8.5 | 78.1 / 1.78 | 77.8 / 1.76 | 77.4 / 1.69 | 83.2 / 2.57 |
| 2 | 9.0 | 88.6 / 3.36 | 87.7 / 3.24 | 88.3 / 3.30 | 92.7 / 4.26 |
| 3 | 9.5 | 91.6 / 3.78 | 91.5 / 3.78 | 91.7 / 3.79 | 95.1 / 4.69 |
| 4 | 10.0 | 94.0 / 4.15 | 92.8 / 3.85 | 93.7 / 4.05 | 96.7 / 4.84 |
| 5 | 10.5 | 94.5 / 4.02 | 93.6 / 3.85 | 94.6 / 4.04 | 97.3 / 4.77 |
| 6 | 11.0 | 96.2 / 4.26 | 95.1 / 4.04 | 95.8 / 4.14 | 98.5 / 4.92 |
| 7 | 11.5 | 96.7 / 4.19 | 95.9 / 4.02 | 96.4 / 4.11 | 98.8 / 4.79 |
| 8 | 12.0 | 97.4 / 4.18 | 96.6 / 4.03 | 97.0 / 4.09 | 99.2 / 4.72 |
| 9 | 12.5 | 98.0 / 4.17 | 97.3 / 4.01 | 97.9 / 4.14 | 99.2 / 4.55 |
| 10 | 13.0 | 98.2 / 4.06 | 97.6 / 3.92 | 98.4 / 4.10 | 99.3 / 4.39 |

Best k per patient, mean bits/min: zero-cal 4.50, zero-cal+EA+AdaBN 4.28, zero-cal+AdaBN+InfoMax 4.41, calibrated 5.22

**6x6 speller (36 choices)**, accuracy % (chance 2.8%) / bits per min, mean over 8 patients

| k flashes per option | s per selection | zero-cal | zero-cal+EA+AdaBN | zero-cal+AdaBN+InfoMax | calibrated |
|---|---|---|---|---|---|
| 1 | 11.0 | 26.0 / 3.42 | 24.3 / 3.24 | 25.2 / 3.26 | 38.2 / 6.11 |
| 2 | 14.0 | 46.6 / 6.55 | 44.9 / 6.22 | 45.8 / 6.39 | 63.2 / 10.33 |
| 3 | 17.0 | 52.9 / 6.49 | 52.7 / 6.39 | 53.4 / 6.54 | 71.1 / 10.53 |
| 4 | 20.0 | 65.9 / 7.84 | 59.8 / 6.67 | 64.5 / 7.43 | 77.7 / 10.08 |
| 5 | 23.0 | 66.2 / 6.68 | 63.0 / 6.26 | 68.1 / 7.02 | 80.9 / 9.34 |
| 6 | 26.0 | 75.2 / 7.36 | 70.6 / 6.70 | 71.8 / 6.81 | 90.2 / 9.86 |
| 7 | 29.0 | 76.2 / 6.70 | 72.3 / 6.23 | 74.5 / 6.43 | 92.6 / 9.30 |
| 8 | 32.0 | 80.4 / 6.60 | 75.7 / 6.07 | 78.2 / 6.29 | 94.9 / 8.80 |
| 9 | 35.0 | 84.3 / 6.54 | 79.9 / 6.11 | 83.1 / 6.41 | 95.1 / 8.08 |
| 10 | 38.0 | 84.8 / 6.07 | 82.4 / 5.89 | 86.0 / 6.25 | 95.8 / 7.54 |

Best k per patient, mean bits/min: zero-cal 9.10, zero-cal+EA+AdaBN 8.03, zero-cal+AdaBN+InfoMax 8.39, calibrated 11.82


## E7 Causal online pipeline, ONNX export and browser-demo check

| Patient | exp1 zero-cal AUC (moabb, offline) | zero-cal AUC, causal pipeline P (3 seeds) | ONNX fp32 vs PyTorch max diff | ONNX fp32 AUC (seed 0) | ONNX int8 QDQ AUC | demo segment: events (targets) | demo AUC | demo pipeline vs training max diff |
|---|---|---|---|---|---|---|---|---|
| S1 | 0.768 | 0.773 | 9.5e-07 | 0.768 | 0.768 | 240 (40) | 0.811 | 9.5e-07 |
| S2 | 0.770 | 0.762 | 1.2e-06 | 0.770 | 0.770 | 240 (40) | 0.835 | 7.2e-07 |
| S3 | 0.844 | 0.849 | 9.5e-07 | 0.852 | 0.852 | 240 (40) | 0.789 | 9.5e-07 |
| S4 | 0.837 | 0.832 | 1.5e-06 | 0.835 | 0.834 | 240 (40) | 0.806 | 9.5e-07 |
| S5 | 0.801 | 0.807 | 9.5e-07 | 0.804 | 0.803 | 240 (40) | 0.761 | 6.9e-07 |
| S6 | 0.777 | 0.770 | 9.5e-07 | 0.771 | 0.770 | 240 (40) | 0.754 | 7.2e-07 |
| S7 | 0.816 | 0.815 | 1.7e-06 | 0.822 | 0.825 | 240 (40) | 0.799 | 1.1e-06 |
| S8 | 0.836 | 0.830 | 6.0e-07 | 0.828 | 0.827 | 240 (40) | 0.822 | 4.8e-07 |

Model cost (from the graph, batch 1, per flash): 453,216 MACs, 1,330 parameters (1.3 KB int8 / 5.2 KB fp32 weights), peak activations 13.0 KB int8 / 52.0 KB fp32. Estimated 14.16-28.33 ms per flash on a Cortex-M4/M33 at 64 MHz (CMSIS-NN int8 at 0.25-0.5 MAC/cycle on Cortex-M4/M33 @ 64 MHz); a flash arrives every 250 ms.
ONNX sizes: fp32 8.4 KB, int8 QDQ 14.1 KB (QDQ adds quantize/dequantize nodes, so the file is not smaller for a model this tiny).

## E4b Label-free adaptation, motor imagery 2-class, EOG regressed out (9 subjects, accuracy %)

Stream = session T (unlabelled, chronological); score = session E. Chance 50%.



| unlabelled trials n | minutes (~7.5 s per trial) | zero-cal, no adaptation | +AdaBN | +AdaBN+InfoMax | +online EA | +online EA+AdaBN | REFERENCE: fine-tune with n LABELLED trials |
|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 81.2 ± 3.5 | n/a | n/a | n/a | n/a | n/a |
| 20 | 2.5 | 81.2 ± 3.5 | 81.3 ± 3.4 | 81.3 ± 3.4 | 79.3 ± 2.6 | 78.9 ± 3.0 | 82.8 ± 3.7 |
| 50 | 6.2 | 81.2 ± 3.5 | 81.5 ± 3.3 | 81.6 ± 3.3 | 79.0 ± 2.9 | 79.4 ± 3.0 | 84.2 ± 2.5 |
| 100 | 12.5 | 81.2 ± 3.5 | 81.6 ± 3.4 | 81.8 ± 3.4 | 79.2 ± 2.8 | 79.3 ± 3.0 | 85.3 ± 3.7 |
| 144 | 18.0 | 81.2 ± 3.5 | 81.6 ± 3.3 | 81.9 ± 3.3 | 79.5 ± 2.7 | 79.5 ± 3.1 | 87.2 ± 4.0 |
| calibrated (all labelled) | | **78.9 ± 5.5** | | | | | |

Zero-cal (81.2) is already at or above calibrated (78.9) here, so there is no gap to close.

## E4c Label-free adaptation, motor imagery 4-class, EOG regressed out (9 subjects, accuracy %)

Stream = session T (unlabelled, chronological); score = session E. Chance 25%.



| unlabelled trials n | minutes (~7.5 s per trial) | zero-cal, no adaptation | +AdaBN | +AdaBN+InfoMax | +online EA | +online EA+AdaBN | REFERENCE: fine-tune with n LABELLED trials |
|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 59.3 ± 9.7 | n/a | n/a | n/a | n/a | n/a |
| 20 | 2.5 | 59.3 ± 9.7 | 59.9 ± 9.9 | 60.0 ± 9.9 | 62.8 ± 9.2 | 61.1 ± 10.5 | 62.7 ± 9.4 |
| 50 | 6.2 | 59.3 ± 9.7 | 60.2 ± 9.8 | 60.5 ± 10.0 | 63.4 ± 9.3 | 62.0 ± 10.1 | 64.2 ± 9.4 |
| 100 | 12.5 | 59.3 ± 9.7 | 60.6 ± 9.7 | 61.0 ± 9.7 | 63.3 ± 9.2 | 62.2 ± 10.3 | 65.7 ± 9.0 |
| 200 | 25.0 | 59.3 ± 9.7 | 60.7 ± 9.4 | 61.1 ± 9.5 | 63.4 ± 9.7 | 62.1 ± 10.0 | 68.7 ± 9.3 |
| 288 | 36.0 | 59.3 ± 9.7 | 60.5 ± 9.3 | 61.2 ± 9.3 | 63.5 ± 9.8 | 62.2 ± 9.8 | 70.4 ± 9.4 |
| calibrated (all labelled) | | **63.7 ± 7.9** | | | | | |

Share of the zero-cal -> calibrated gap closed without labels at n = 288: +AdaBN: +26%, +AdaBN+InfoMax: +43%, +online EA: +94%, +online EA+AdaBN: +64%

## Runtime

adapt_mi2_eog: 9 jobs, 0.43 GPU-h
adapt_mi4_eog: 9 jobs, 0.87 GPU-h
als: 8 jobs, 0.40 GPU-h
TOTAL exp2 GPU container time: 1.70 h
