"""Run all exp1 parts on Modal GPUs.

    modal run modal_app.py --smoke            # 1 subject per part, 1-2 epochs (pipeline check)
    modal run modal_app.py                    # full run
    modal run modal_app.py --parts p300       # one part only

Results land in results/<part>.json next to this file.
"""
import json
import os
import time

import modal

APP_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE = "/cache/npz"
SRC = "/root/cbramod_src"
WEIGHTS = "/cache/hf/pretrained_weights.pth"
GPU = "A10G"

app = modal.App("mozilla-exp1-bci")
vol = modal.Volume.from_name("mozilla-exp1-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "moabb==1.1.1", "pyriemann>=0.6,<0.7", "scikit-learn==1.5.2", "einops",
                 "huggingface_hub")
    .env({"MNE_DATA": "/cache/mne_data", "MNE_DATASETS_BNCI_PATH": "/cache/mne_data"})
    .add_local_dir(os.path.join(APP_DIR, "bci"), "/root/bci")
    .add_local_dir(os.path.join(APP_DIR, "cbramod_src", "models"), f"{SRC}/models")
)


@app.function(image=image, volumes={"/cache": vol}, timeout=3600, cpu=4, memory=16384)
def prep():
    os.makedirs("/cache/mne_data", exist_ok=True)
    from huggingface_hub import hf_hub_download
    from bci.data import build_cache

    if not os.path.exists(WEIGHTS):
        hf_hub_download("weighting666/CBraMod", "pretrained_weights.pth", local_dir="/cache/hf")
    report = build_cache(CACHE)
    vol.commit()
    return report


@app.function(image=image, gpu=GPU, volumes={"/cache": vol}, timeout=7200, memory=16384)
def mi_eegnet(n_classes, subject, seeds, smoke):
    from bci.experiments import run_mi_eegnet
    return run_mi_eegnet(CACHE, n_classes, subject, seeds, smoke)


@app.function(image=image, gpu=GPU, volumes={"/cache": vol}, timeout=7200, memory=16384)
def mi_cbramod(n_classes, subject, seed, smoke):
    from bci.experiments import run_mi_cbramod
    return run_mi_cbramod(CACHE, SRC, WEIGHTS, n_classes, subject, seed, smoke)


@app.function(image=image, gpu=GPU, volumes={"/cache": vol}, timeout=7200, memory=16384)
def p300(name, subject, seeds, smoke):
    from bci.experiments import run_p300
    return run_p300(CACHE, name, subject, seeds, smoke)


@app.function(image=image, gpu=GPU, volumes={"/cache": vol}, timeout=7200, memory=16384)
def mi_eog(subject, seeds, smoke):
    from bci.experiments import run_mi_eog_control
    return run_mi_eog_control(CACHE, subject, seeds, smoke)


@app.function(image=image, volumes={"/cache": vol}, timeout=1200, cpu=2)
def inspect_008():
    """Print the raw .mat structure of BNCI2014_008 subject 1 (stim codes, timing)."""
    import numpy as np
    import scipy.io
    from moabb.datasets import BNCI2014_008

    paths = BNCI2014_008().data_path(1)
    out = {"paths": [str(p) for p in paths]}
    m = scipy.io.loadmat(paths[0], struct_as_record=False, squeeze_me=True)
    out["keys"] = [k for k in m if not k.startswith("__")]
    d = m["data"]
    for f in d._fieldnames:
        v = getattr(d, f)
        a = np.asarray(v)
        out[f] = {"shape": list(a.shape), "dtype": str(a.dtype),
                  "head": a.ravel()[:30].tolist() if a.dtype.kind in "iuf" else str(v)[:200]}
    for f in ("y_stim", "y"):
        if f in d._fieldnames:
            a = np.asarray(getattr(d, f)).ravel()
            on = np.flatnonzero((a[1:] > 0) & (a[:-1] == 0)) + 1
            out[f + "_onsets"] = {"n": int(len(on)), "median_diff": float(np.median(np.diff(on))) if len(on) > 1 else None,
                                  "unique": np.unique(a).tolist()[:20], "first_codes": a[on[:24]].tolist()}
    return out


@app.local_entrypoint()
def show_008():
    print(json.dumps(inspect_008.remote(), indent=1, default=str))


@app.local_entrypoint()
def main(smoke: bool = False, parts: str = "mi_eegnet,mi_cbramod,p300"):
    t0 = time.time()
    report = prep.remote()
    print("prep:", json.dumps(report, default=str)[:2000])
    seeds = [0] if smoke else [0, 1, 2]
    mi_subjects = [1] if smoke else list(range(1, 10))
    calls = []
    wanted = parts.split(",")
    if "mi_eegnet" in wanted:
        for n in (2, 4):
            calls += [(f"mi{n}_eegnet", mi_eegnet.spawn(n, s, seeds, smoke)) for s in mi_subjects]
    if "mi_cbramod" in wanted:
        for n in (2, 4):
            calls += [(f"mi{n}_cbramod", mi_cbramod.spawn(n, s, 0, smoke)) for s in mi_subjects]
    if "mi_eog" in wanted:
        calls += [("mi2_eog_control", mi_eog.spawn(s, seeds, smoke)) for s in mi_subjects]
    if "p300" in wanted:
        for name in ("BNCI2014_008", "BNCI2014_009"):
            info = report.get(f"p300_{name}")
            if isinstance(info, dict) and "error" in info:
                print("skip", name, info)
                continue
            n_sub = 8 if name == "BNCI2014_008" else 10
            subs = [1] if smoke else list(range(1, n_sub + 1))
            calls += [(f"p300_{name}", p300.spawn(name, s, seeds, smoke)) for s in subs]
    out = {}
    for part, call in calls:
        try:
            res = call.get()
        except Exception as e:
            res = {"part": part, "error": repr(e)[:500]}
        out.setdefault(part, []).append(res)
        print(part, res.get("subject"), res.get("wall_s"), "ERR" if "error" in res else "ok")
    res_dir = os.path.join(APP_DIR, "results_smoke" if smoke else "results")
    os.makedirs(res_dir, exist_ok=True)
    for part, rows in out.items():
        with open(os.path.join(res_dir, f"{part}.json"), "w") as f:
            json.dump(rows, f, indent=1)
    with open(os.path.join(res_dir, "prep_report.json"), "w") as f:
        json.dump(report, f, indent=1, default=str)
    print(f"done in {time.time() - t0:.0f} s")
