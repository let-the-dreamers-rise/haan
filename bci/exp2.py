"""exp2: label-free adaptation (E4), selections/ITR (E5), on-device export (E6/E7)."""
import base64
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from .adapt import adabn, ea_apply, ea_ref, fewshot, im_adapt
from .als import FS, load_als
from .data import MI_FS, MI_SAMPLES, load_cached
from .experiments import regress_eog
from .nets import EEGNet
from .speller import log_odds, speller_curves
from .train import DEVICE, balanced_weights, evaluate, fit, predict_proba, set_seed

SC = 1.0 / 100.0


def _curves(loso, loso_ea, Xa_all, ya_all, Xte, yte, checkpoints, prior, n_classes, seed):
    out = {}
    for n in checkpoints:
        Xa, ya = Xa_all[:n], ya_all[:n]
        r = {"none": evaluate(loso, Xte, yte)}
        if n >= 2:
            r["adabn"] = evaluate(adabn(loso, Xa), Xte, yte)
            r["adabn_im"] = evaluate(im_adapt(loso, Xa, prior), Xte, yte)
        if n >= 10:
            R = ea_ref(Xa)
            r["ea"] = evaluate(loso_ea, ea_apply(R, Xte), yte)
            r["ea_adabn"] = evaluate(adabn(loso_ea, ea_apply(R, Xa)), ea_apply(R, Xte), yte)
            fs = fewshot(loso, Xa, ya, n_classes, seed)
            if fs is not None:
                r["fewshot_labelled"] = evaluate(fs, Xte, yte)
        out[str(n)] = r
    return out


def run_adapt_mi(cache, key, n_classes, target, seeds, smoke=False):
    """MI with EOG regressed out. Stream = target session T (unlabelled), test = session E."""
    t0 = time.time()
    D = load_cached(cache, key)
    prep = {s: {k: regress_eog(D[s][f"X{k}"], D[s][f"O{k}"]) * SC for k in ("T", "E")} for s in D}
    others = [s for s in sorted(D) if s != target]
    XT, XE = prep[target]["T"], prep[target]["E"]
    yT, yE = D[target]["yT"], D[target]["yE"]
    cps = [c for c in ([0, 20, 50, 100, 144] if n_classes == 2 else [0, 20, 50, 100, 200, 288]) if c <= len(yT)]
    ep_w, ep_l = (2, 2) if smoke else (300, 100)
    Xtr = np.concatenate([prep[s][k] for s in others for k in ("T", "E")])
    Xtr_ea = np.concatenate([ea_apply(ea_ref(prep[s][k]), prep[s][k]) for s in others for k in ("T", "E")])
    ytr = np.concatenate([D[s][f"y{k}"] for s in others for k in ("T", "E")])
    prior = [1.0 / n_classes] * n_classes
    recs = []
    for seed in seeds:
        set_seed(seed)
        w = fit(EEGNet(22, MI_SAMPLES, n_classes, MI_FS, drop=0.5), XT, yT, ep_w, 1e-3, seed)
        set_seed(seed)
        loso = fit(EEGNet(22, MI_SAMPLES, n_classes, MI_FS, drop=0.25), Xtr, ytr, ep_l, 1e-3, seed)
        set_seed(seed)
        loso_ea = fit(EEGNet(22, MI_SAMPLES, n_classes, MI_FS, drop=0.25), Xtr_ea, ytr, ep_l, 1e-3, seed)
        recs.append({"seed": seed, "calibrated": evaluate(w, XE, yE),
                     "curves": _curves(loso, loso_ea, XT, yT, XE, yE, cps, prior, n_classes, seed)})
    return {"part": f"adapt_{key}", "subject": target, "records": recs, "trial_s": 7.5,
            "wall_s": round(time.time() - t0, 1), "device": DEVICE}


def _timing(ep):
    on, char = ep["onset"], ep["char"]
    soa = float(np.median(np.diff(on))) / FS
    starts = np.array([on[char == c][0] for c in np.unique(char)])
    n_flash_char = int(np.median([np.sum(char == c) for c in np.unique(char)]))
    pause = float(np.median(np.diff(starts))) / FS - n_flash_char * soa
    return soa, max(pause, 0.0)


def run_als(cache, target, seeds, smoke=False, export=True):
    t0 = time.time()
    E = load_als(cache)
    ep = E[target]
    X, y = ep["X"], ep["y"]
    h = len(y) // 2
    others = [s for s in sorted(E) if s != target]
    Xo = np.concatenate([E[s]["X"] for s in others])
    yo = np.concatenate([E[s]["y"] for s in others])
    Xo_ea = np.concatenate([ea_apply(ea_ref(E[s]["X"]), E[s]["X"]) for s in others])
    Xw, yw, Xte, yte = X[:h], y[:h], X[h:], y[h:]
    soa, pause = _timing(ep)
    test_chars = [c for c in np.unique(ep["char"]) if np.arange(len(y))[ep["char"] == c].min() >= h]
    cps = [0, 20, 50, 100, 200, 400, 1000, h]
    ep_w, ep_l = (2, 1) if smoke else (100, 30)
    prior = [5.0 / 6.0, 1.0 / 6.0]
    n_ch, n_t = X.shape[1], X.shape[2]
    recs, export_out = [], None
    for seed in seeds:
        set_seed(seed)
        w = fit(EEGNet(n_ch, n_t, 2, 128, drop=0.5), Xw, yw, ep_w, 1e-3, seed, class_weight=balanced_weights(yw, 2))
        set_seed(seed)
        loso = fit(EEGNet(n_ch, n_t, 2, 128, drop=0.25), Xo, yo, ep_l, 1e-3, seed, class_weight=balanced_weights(yo, 2))
        set_seed(seed)
        loso_ea = fit(EEGNet(n_ch, n_t, 2, 128, drop=0.25), Xo_ea, yo, ep_l, 1e-3, seed, class_weight=balanced_weights(yo, 2))
        rec = {"seed": seed, "calibrated": evaluate(w, Xte, yte),
               "curves": _curves(loso, loso_ea, Xw, yw, Xte, yte, cps, prior, 2, seed)}
        R = ea_ref(Xw)
        models = {"calibrated": (w, Xte), "zero_cal": (loso, Xte),
                  "zero_cal_adabn_im": (im_adapt(loso, Xw, prior), Xte),
                  "zero_cal_ea_adabn": (adabn(loso_ea, ea_apply(R, Xw)), ea_apply(R, Xte))}
        rec["speller"] = {}
        for name, (m, Xs) in models.items():
            sc = log_odds(predict_proba(m, Xs, DEVICE))
            rec["speller"][name] = speller_curves(sc, yte, ep["code"][h:], ep["char"][h:], test_chars, soa, pause)
        recs.append(rec)
        if export and seed == seeds[0]:
            export_out = _export(cache, target, ep, h, loso, Xo, Xte, yte)
    return {"part": "als", "subject": target, "records": recs, "timing": {"soa_s": soa, "pause_s": pause},
            "n_test_chars": len(test_chars), "export": export_out,
            "wall_s": round(time.time() - t0, 1), "device": DEVICE}


def _export(cache, target, ep, h, loso, Xo, Xte, yte):
    from .export import build_demo, int8_qdq, model_cost, ort_scores, to_onnx_bytes, torch_scores
    from .als import load_mat

    out = {}
    try:
        fp = to_onnx_bytes(loso, Xte.shape[1], Xte.shape[2])
        s_t, s_o = torch_scores(loso, Xte), ort_scores(fp, Xte)
        out["onnx_fp32"] = {"max_abs_diff_vs_torch": float(np.max(np.abs(s_t - s_o))),
                            "auc_test_half": float(roc_auc_score(yte, s_o)), "kb": round(len(fp) / 1024, 1)}
        out["onnx_fp32_b64"] = base64.b64encode(fp).decode()
        try:
            rng = np.random.default_rng(0)
            q = int8_qdq(fp, Xo[rng.choice(len(Xo), 256, replace=False)])
            s_q = ort_scores(q, Xte)
            out["onnx_int8"] = {"auc_test_half": float(roc_auc_score(yte, s_q)), "kb": round(len(q) / 1024, 1),
                                "max_abs_diff_vs_fp32": float(np.max(np.abs(s_q - s_o)))}
            out["onnx_int8_b64"] = base64.b64encode(q).decode()
        except Exception as e:
            out["onnx_int8_error"] = repr(e)[:400]
        out["cost"] = model_cost(loso, Xte.shape[1], Xte.shape[2])
        raw = load_als(cache, raw=True)[target]["raw"]
        path, m = load_mat(target)
        channels = [str(c) for c in np.atleast_1d(m.channels)]
        meta, bin_bytes, check = build_demo(target, raw, ep, h, channels, str(path).split("/")[-1], fp, loso)
        out["demo_meta"] = meta
        out["demo_bin_b64"] = base64.b64encode(bin_bytes).decode()
        out["demo_check"] = check
    except Exception as e:
        out["error"] = repr(e)[:600]
    return out
