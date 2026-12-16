"""One function per (experiment, held-out subject). Each returns a JSON-able dict.

Zero calibration = leave-one-subject-out (LOSO): the model never sees any data of the
test subject. 'LOSO+EA' additionally whitens each subject with its own UNLABELLED
trials (Euclidean alignment) - no labels, but it does need a short unlabelled recording.
"""
import time

import numpy as np

from .data import MI_FS, load_cached
from .data import MI_SAMPLES as MI_SAMPLES_
from .nets import CBraModClassifier, EEGNet
from .train import (DEVICE, balanced_weights, euclidean_align, evaluate, fit, metrics,
                    quant_report, set_seed)

SCALE = 1.0 / 100.0  # microvolts / 100, the CBraMod convention; used for every model


def _stack(D, subjects, keys, transform):
    X = np.concatenate([transform(D[s][f"X{k}"]) for s in subjects for k in keys])
    y = np.concatenate([D[s][f"y{k}"] for s in subjects for k in keys])
    return X, y


def run_mi_eegnet(cache, n_classes, target, seeds, smoke=False):
    t0 = time.time()
    D = load_cached(cache, f"mi{n_classes}")
    others = [s for s in sorted(D) if s != target]
    tgt = D[target]
    ep_within, ep_loso = (2, 2) if smoke else (300, 100)
    raw = lambda X: X * SCALE
    records = []
    for seed in seeds:
        rec = {"subject": target, "seed": seed, "n_classes": n_classes}
        # (a) calibrated baseline: train on target session T, test on target session E
        set_seed(seed)
        m = EEGNet(22, 800, n_classes, MI_FS, drop=0.5)
        fit(m, raw(tgt["XT"]), tgt["yT"], ep_within, 1e-3, seed)
        rec["within"] = evaluate(m, raw(tgt["XE"]), tgt["yE"])
        # (b) zero calibration: train on the 8 other subjects (both sessions)
        Xtr, ytr = _stack(D, others, ("T", "E"), raw)
        set_seed(seed)
        m = EEGNet(22, 800, n_classes, MI_FS, drop=0.25)
        fit(m, Xtr, ytr, ep_loso, 1e-3, seed)
        rec["loso"] = evaluate(m, raw(tgt["XE"]), tgt["yE"])
        if seed == seeds[0]:
            rec["quant_loso"] = quant_report(m, Xtr, raw(tgt["XE"]), tgt["yE"], "static", seed)
        # (b') zero calibration + unlabelled Euclidean alignment per subject/session
        Xtr, ytr = _stack(D, others, ("T", "E"), euclidean_align)
        Xte = euclidean_align(tgt["XE"])
        set_seed(seed)
        m = EEGNet(22, 800, n_classes, MI_FS, drop=0.25)
        fit(m, Xtr, ytr, ep_loso, 1e-3, seed)
        rec["loso_ea"] = evaluate(m, Xte, tgt["yE"])
        if seed == seeds[0]:
            rec["quant_loso_ea"] = quant_report(m, Xtr, Xte, tgt["yE"], "static", seed)
        records.append(rec)
    return {"part": f"mi{n_classes}_eegnet", "subject": target, "records": records,
            "wall_s": round(time.time() - t0, 1), "device": DEVICE}


def run_mi_cbramod(cache, src_dir, weights, n_classes, target, seed, smoke=False):
    t0 = time.time()
    D = load_cached(cache, f"mi{n_classes}")
    others = [s for s in sorted(D) if s != target]
    tgt = D[target]
    raw = lambda X: X * SCALE
    Xtr, ytr = _stack(D, others, ("T", "E"), raw)
    rec = {"subject": target, "seed": seed, "n_classes": n_classes}
    for name, w in (("loso_cbramod", weights), ("loso_cbramod_scratch", None)):
        if name.endswith("scratch") and not smoke and n_classes == 4:
            continue  # scratch control only for the 2-class yes/no task (time budget)
        set_seed(seed)
        m = CBraModClassifier(src_dir, w, 22, 4, n_classes, dropout=0.1)
        groups = [{"params": m.backbone.parameters(), "lr": 1e-4},
                  {"params": m.head.parameters(), "lr": 5e-4}]
        fit(m, Xtr, ytr, 1 if smoke else 30, 1e-4, seed, bs=64, wd=5e-2, groups=groups, amp=True)
        rec[name] = evaluate(m, raw(tgt["XE"]), tgt["yE"])
        if w is not None:
            rec["quant_" + name] = quant_report(m, Xtr, raw(tgt["XE"]), tgt["yE"], "dynamic", seed,
                                               n_calib=64)
    return {"part": f"mi{n_classes}_cbramod", "subject": target, "records": [rec],
            "wall_s": round(time.time() - t0, 1), "device": DEVICE}


def regress_eog(X, O):
    """Label-free linear EOG removal for one subject/session: X -= O @ B (least squares)."""
    Xf = X.transpose(0, 2, 1).reshape(-1, X.shape[1]).astype(np.float64)
    Of = O.transpose(0, 2, 1).reshape(-1, O.shape[1]).astype(np.float64)
    Of = np.hstack([Of, np.ones((len(Of), 1))])
    B, *_ = np.linalg.lstsq(Of, Xf, rcond=None)
    clean = (Xf - Of @ B).reshape(X.shape[0], X.shape[2], X.shape[1]).transpose(0, 2, 1)
    return clean.astype(np.float32)


def run_mi_eog_control(cache, target, seeds, smoke=False):
    """Confound check for 2-class MI: how much of left/right is decodable from eye channels,
    and what survives when EOG is regressed out of the EEG."""
    t0 = time.time()
    D = load_cached(cache, "mi2_eog")
    others = [s for s in sorted(D) if s != target]
    ep_within, ep_loso = (2, 2) if smoke else (300, 100)
    views = {
        "eeg": lambda d, k: d[f"X{k}"] * SCALE,
        "eog_only": lambda d, k: d[f"O{k}"] * SCALE,
        "eeg_eog_regressed": lambda d, k: regress_eog(d[f"X{k}"], d[f"O{k}"]) * SCALE,
    }
    records = []
    for seed in seeds:
        rec = {"subject": target, "seed": seed}
        for view, get in views.items():
            tgt = D[target]
            XT, XE = get(tgt, "T"), get(tgt, "E")
            n_ch = XT.shape[1]
            set_seed(seed)
            m = EEGNet(n_ch, MI_SAMPLES_, 2, MI_FS, drop=0.5)
            fit(m, XT, tgt["yT"], ep_within, 1e-3, seed)
            rec[f"{view}_within"] = evaluate(m, XE, tgt["yE"])
            Xtr = np.concatenate([get(D[s], k) for s in others for k in ("T", "E")])
            ytr = np.concatenate([D[s][f"y{k}"] for s in others for k in ("T", "E")])
            set_seed(seed)
            m = EEGNet(n_ch, MI_SAMPLES_, 2, MI_FS, drop=0.25)
            fit(m, Xtr, ytr, ep_loso, 1e-3, seed)
            rec[f"{view}_loso"] = evaluate(m, XE, tgt["yE"])
        records.append(rec)
    return {"part": "mi2_eog_control", "subject": target, "records": records,
            "wall_s": round(time.time() - t0, 1), "device": DEVICE}


def _riemann_pipe():
    from pyriemann.estimation import XdawnCovariances
    from pyriemann.tangentspace import TangentSpace
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    return make_pipeline(XdawnCovariances(nfilter=4, estimator="lwf", xdawn_estimator="scm"),
                         TangentSpace(metric="riemann"),
                         LogisticRegression(class_weight="balanced", max_iter=2000))


def run_p300(cache, name, target, seeds, smoke=False):
    """Target vs non-target. Calibrated = first half (chronological) of the patient's own
    epochs; test = second half for every method."""
    t0 = time.time()
    D = load_cached(cache, f"p300_{name}")
    others = [s for s in sorted(D) if s != target]
    X, y = D[target]["X"], D[target]["y"]
    h = len(y) // 2
    Xw, yw, Xte, yte = X[:h], y[:h], X[h:], y[h:]
    Xo = np.concatenate([D[s]["X"] for s in others])
    yo = np.concatenate([D[s]["y"] for s in others])
    n_ch, n_t = X.shape[1], X.shape[2]
    rec = {"subject": target, "dataset": name, "n_train_within": int(h), "n_test": int(len(yte)),
           "n_train_loso": int(len(yo)), "test_target_rate": float(yte.mean())}
    # xDAWN + Riemannian tangent space + logistic regression (a standard P300 baseline)
    if not smoke:
        rec["riemann_within"] = metrics(yte, _riemann_pipe().fit(Xw, yw).predict_proba(Xte))
        rec["riemann_loso"] = metrics(yte, _riemann_pipe().fit(Xo, yo).predict_proba(Xte))
    ep_w, ep_l = (2, 1) if smoke else (100, 30)
    raw = lambda A: A * SCALE
    seeds_out = []
    for seed in seeds:
        r = {"seed": seed}
        set_seed(seed)
        m = EEGNet(n_ch, n_t, 2, 128, drop=0.5)
        fit(m, raw(Xw), yw, ep_w, 1e-3, seed, class_weight=balanced_weights(yw, 2))
        r["eegnet_within"] = evaluate(m, raw(Xte), yte)
        set_seed(seed)
        m = EEGNet(n_ch, n_t, 2, 128, drop=0.25)
        fit(m, raw(Xo), yo, ep_l, 1e-3, seed, class_weight=balanced_weights(yo, 2))
        r["eegnet_loso"] = evaluate(m, raw(Xte), yte)
        if seed == seeds[0]:
            r["quant_eegnet_loso"] = quant_report(m, raw(Xo), raw(Xte), yte, "static", seed)
        Xo_ea = np.concatenate([euclidean_align(D[s]["X"]) for s in others])
        set_seed(seed)
        m = EEGNet(n_ch, n_t, 2, 128, drop=0.25)
        fit(m, Xo_ea, yo, ep_l, 1e-3, seed, class_weight=balanced_weights(yo, 2))
        # EA reference for the test patient = their own unlabelled test-half epochs
        r["eegnet_loso_ea"] = evaluate(m, euclidean_align(Xte), yte)
        seeds_out.append(r)
    rec["seeds"] = seeds_out
    return {"part": f"p300_{name}", "subject": target, "records": [rec],
            "wall_s": round(time.time() - t0, 1), "device": DEVICE}
