"""exp2 on Modal: E4 label-free adaptation, E5 selections/ITR, E6/E7 on-device export + demo files.

    modal run modal_app2.py --smoke
    modal run modal_app2.py                  # parts: als,mi2,mi4

Writes results2/<part>.json and demo_assets/ (+ demo_assets.zip) next to this file.
"""
import json
import os
import time

import modal

APP_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE = "/cache/npz"
GPU = "A10G"

app = modal.App("mozilla-exp2-bci")
vol = modal.Volume.from_name("mozilla-exp1-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "moabb==1.1.1", "pyriemann>=0.6,<0.7", "scikit-learn==1.5.2",
                 "einops", "huggingface_hub", "onnx==1.17.0", "onnxruntime==1.20.1")
    .env({"MNE_DATA": "/cache/mne_data", "MNE_DATASETS_BNCI_PATH": "/cache/mne_data"})
    .add_local_dir(os.path.join(APP_DIR, "bci"), "/root/bci")
)


@app.function(image=image, volumes={"/cache": vol}, timeout=3600, cpu=4, memory=16384)
def prep2():
    from bci.als import build_als_cache
    from bci.data import build_cache

    report = {"data": build_cache(CACHE), "als": build_als_cache(CACHE)}
    vol.commit()
    return report


def _save(res, part, subject, smoke):
    """Every job writes its own result to the volume, so a dropped laptop connection loses nothing."""
    d = f"/cache/results2{'_smoke' if smoke else ''}/{part}"
    os.makedirs(d, exist_ok=True)
    json.dump(res, open(f"{d}/S{subject}.json", "w"))
    vol.commit()
    return {"part": part, "subject": subject, "wall_s": res.get("wall_s"), "saved": d}


@app.function(image=image, gpu=GPU, volumes={"/cache": vol}, timeout=7200, memory=32768)
def adapt_mi(key, n_classes, subject, seeds, smoke):
    from bci.exp2 import run_adapt_mi
    return _save(run_adapt_mi(CACHE, key, n_classes, subject, seeds, smoke), f"adapt_{key}", subject, smoke)


@app.function(image=image, gpu=GPU, volumes={"/cache": vol}, timeout=7200, memory=32768)
def als(subject, seeds, smoke):
    from bci.exp2 import run_als
    return _save(run_als(CACHE, subject, seeds, smoke), "als", subject, smoke)


@app.function(image=image, volumes={"/cache": vol}, timeout=600, cpu=2)
def debug_chars(subject=1):
    import numpy as np
    from bci.als import load_als

    ep = load_als(CACHE)[subject]
    out = []
    for c in np.unique(ep["char"]):
        m = ep["char"] == c
        cd, yy = ep["code"][m], ep["y"][m]
        out.append({"char": int(c), "n": int(m.sum()), "target_codes": sorted(set(cd[yy == 1].tolist())),
                    "reps": [int(np.sum(cd == k)) for k in range(1, 13)]})
    return out


@app.local_entrypoint()
def show_chars():
    for r in debug_chars.remote(1):
        print(r)


@app.local_entrypoint()
def main(smoke: bool = False, parts: str = "als,mi2,mi4"):
    t0 = time.time()
    report = prep2.remote()
    print("prep:", json.dumps(report, default=str)[:1500])
    seeds = [0] if smoke else [0, 1, 2]
    calls, wanted = [], parts.split(",")
    if "als" in wanted:
        calls += [("als", als.spawn(s, seeds, smoke)) for s in ([1] if smoke else range(1, 9))]
    for key, n in (("mi2", 2), ("mi4", 4)):
        if key in wanted:
            calls += [(f"adapt_{key}_eog", adapt_mi.spawn(f"{key}_eog", n, s, seeds, smoke))
                      for s in ([1] if smoke else range(1, 10))]
    # Results are saved on the volume by each job; fetch them afterwards with
    #   modal volume get mozilla-exp1-cache results2 results2_raw   and   python collect2.py
    for part, call in calls:
        try:
            res = call.get()
            print(part, res.get("subject"), res.get("wall_s"), "saved")
        except Exception as e:
            print(part, "ERR", repr(e)[:300])
    print(f"done in {time.time() - t0:.0f} s")
