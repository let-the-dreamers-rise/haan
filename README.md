# haan: an open, on-device, zero-calibration EEG yes/no decoder for people with ALS

*haan* is Hindi for "yes".

People with late-stage ALS can lose every muscle they could use to answer a question. EEG brain-computer interfaces can give them a yes/no channel. Today each new user needs a labelled calibration session first, and the decoding usually runs in a vendor's cloud. This repository tests whether a tiny model, trained only on *other* people, can answer yes/no for a new patient straight away, on the device, from raw signal.

**Short answer, from public data:** yes. On 8 ALS patients the model never saw, zero-calibration yes/no reaches **94 % at 10 s per answer** and **98 % at 13 s** (calibrated per patient: 97 % / 99 %). It is a 1,330-parameter EEGNet (1.3 KB int8, ~0.45 M MACs per flash) that runs from raw microvolts through a causal filter, in ONNX, with outputs identical to the training pipeline (max diff 1e-6).

## Results

Full numbers, per subject and per seed: [`result.md`](result.md) (exp1) and [`result2.md`](result2.md) (exp2). Raw JSON: `results/`, `results2/`.

All results use leave-one-subject-out (LOSO) evaluation: the model never sees any data from the test person ("zero calibration"). Fixed epochs and seeds (0, 1, 2), with no test data used for model selection.

| Task (data) | Zero-calibration | Calibrated on the person | Chance |
|---|---|---|---|
| P300, single flash, 8 ALS patients (BNCI2014_008) | AUC 0.805 ± 0.033 | AUC 0.870 ± 0.041 | 0.5 |
| Yes/no, 4 flashes per option, 10 s per answer (ALS) | 94.0 % | 96.7 % | 50 % |
| Yes/no, 10 flashes per option, 13 s per answer (ALS) | 98.2 % | 99.3 % | 50 % |
| 6x6 speller, 10 repetitions (ALS) | 84.8 % | 95.8 % | 2.8 % |
| Best information rate, yes/no / speller (ALS) | 4.5 / 9.1 bits/min | 5.2 / 11.8 bits/min | |
| Motor imagery left vs right, eye artifacts regressed out (BNCI2014_001, 9 healthy) | 81.2 % | 78.9 % | 50 % |
| Motor imagery 4-class, eye artifacts regressed out | 59.3 % (63.5 % after 20+ unlabelled trials, online EA) | 63.7 % | 25 % |
| int8 vs fp32 (all tasks) | within 1 point / 0.003 AUC | | |

What did **not** work, reported straight:

- **Label-free adaptation does not help the P300.** AdaBN, InfoMax, online Euclidean alignment and their combinations leave ALS AUC at 0.80. Fine-tuning on confirmed (labelled) answers does: 0.830 after 400 flashes (1.7 min). So the system should start at zero calibration and learn from the answers the person confirms.
- **A pretrained EEG foundation model (CBraMod) was worse than EEGNet** here (78.7 % vs 84.2 % motor imagery 2-class, exp1, before EOG regression) and thousands of times larger.
- **Eye movements inflate left/right motor imagery.** The 3 EOG channels alone decode left vs right at 80.8 % zero-calibration, because the arrow cue makes people look. All motor-imagery numbers above are after regressing EOG out. A locked-in patient cannot move their eyes, so the un-regressed numbers would overstate what they get.
- The yes/no result is simulated inside a 6x6 speller recording (1-in-6 targets). A real 2-option interface changes target probability and needs a live test. One dataset, one lab, 8 patients.

## Reproduce

Needs Python 3.11+, a [Modal](https://modal.com) account (about $8 of A10G time for everything), and this repo.

```bash
pip install modal
git clone https://github.com/wjq-learning/CBraMod cbramod_src   # only for the CBraMod comparison (MIT)
modal run modal_app.py                 # exp1: E1 motor imagery, E2 P300, E3 int8  (~25 min)
modal run modal_app.py --parts mi_eog  # exp1: eye-movement control
python make_report.py                  # -> results/tables.md
modal run --detach modal_app2.py::main # exp2: E4 adaptation, E5 speller/ITR, E7 export (~15 min)
modal volume get mozilla-exp1-cache /results2/ results2_raw/
python collect2.py                     # -> results2/*.json, demo/assets/, demo/assets.zip
python make_report2.py                 # -> results2/tables2.md
```

If your Modal client is older than the workspace image builder, set `MODAL_IMAGE_BUILDER_VERSION=2025.06`. Datasets download automatically through [MOABB](https://github.com/NeuroTechX/moabb) into a Modal volume; nothing is downloaded to your machine.

## Layout

| Path | What |
|---|---|
| `bci/data.py` | Dataset download and preprocessing caches (MOABB, MNE) |
| `bci/nets.py` | EEGNet-8,2 and the CBraMod wrapper |
| `bci/train.py` | Training, metrics, Euclidean alignment, int8 PTQ |
| `bci/experiments.py` | exp1: E1 motor imagery, E2 P300, EOG control |
| `bci/als.py` | Causal online pipeline P from the raw ALS files, with row/column codes |
| `bci/adapt.py` | Label-free adaptation: AdaBN, InfoMax, online EA (+ labelled few-shot reference) |
| `bci/speller.py` | Yes/no and 6x6 selection accuracy, Wolpaw ITR |
| `bci/export.py` | ONNX fp32 / int8 QDQ export, MCU cost estimate, browser-demo files and their independent check |
| `modal_app.py`, `modal_app2.py` | Modal entry points for exp1 / exp2 |
| `demo/assets/` | Per-patient ONNX models + verbatim 90 s raw segments for an in-browser demo (see below) |

## On-device pipeline (what the demo runs)

Raw microvolts at 256 Hz, 8 channels (Fz Cz Pz Oz P3 P4 PO7 PO8) → causal 4th-order Butterworth band-pass 1–20 Hz (second-order sections, zero initial state) → for each flash at sample t, take samples [t, t+205), keep every 2nd (103 samples) → ×0.01 → model input `x` [1, 8, 103] → output `logit` [1, 1] = target minus non-target logit. Sum the logits of each option's flashes and pick the larger. `demo/assets/raw_S*.json` holds the filter coefficients and event list; `manifest.json` lists every file and the per-patient check.

## Data and licences

- Code: Apache-2.0 (`LICENSE`).
- **BNCI2014_008** (P300 speller, 8 ALS patients): Riccio et al. 2013, *Front. Hum. Neurosci.*, doi:10.3389/fnhum.2013.00732, Fondazione Santa Lucia, via BNCI Horizon 2020, **CC BY-NC-ND 4.0**. `demo/assets/raw_S*.bin` are verbatim excerpts: format converted only (float64 → float32), no changes to the signal values. No filtered or derived EEG is redistributed.
- **BNCI2014_001** (BCI Competition IV 2a) and **BNCI2014_009**: downloaded at run time from BNCI Horizon 2020 through MOABB; not redistributed here. See each dataset's page for its licence.
- CBraMod (Wang et al., ICLR 2025): code MIT, weights from huggingface.co/weighting666/CBraMod (Apache-2.0); not redistributed here.

## Status

Research prototype; not a medical device. Nothing here has been tested with a patient or on a microcontroller yet. The next step is a live 2-option test on open hardware (OpenBCI-class, 8 channels).

## Live demo

`demo/` is a static page (no build step) that runs the whole pipeline in the browser with onnxruntime-web (vendored, MIT, see `demo/vendor/NOTICE.txt`): it loads the 8 verbatim raw segments and per-patient models once, then filters, windows and decodes in the tab and sends nothing. The yes/no replay draws the attended option's flashes from the patient's recorded target flashes and the other option's from non-target flashes; the decoder sees only the raw signal. Run it locally with `cd demo && python -m http.server` and open http://localhost:8000.
