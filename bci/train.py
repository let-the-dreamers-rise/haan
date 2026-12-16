"""Training, evaluation, Euclidean alignment and int8 quantization helpers."""
import copy
import io
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def balanced_weights(y, n_classes):
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    return (len(y) / (n_classes * np.maximum(counts, 1))).tolist()


def fit(model, X, y, epochs, lr, seed, bs=64, wd=0.0, class_weight=None, groups=None, amp=False):
    """Fixed-epoch training (no early stopping, so no test data is ever used for selection)."""
    dev = DEVICE
    model.to(dev).train()
    Xt = torch.as_tensor(X, dtype=torch.float32, device=dev)
    yt = torch.as_tensor(y, dtype=torch.long, device=dev)
    opt = torch.optim.AdamW(groups if groups is not None else model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    w = torch.as_tensor(class_weight, dtype=torch.float32, device=dev) if class_weight else None
    loss_fn = nn.CrossEntropyLoss(weight=w)
    gen = torch.Generator().manual_seed(seed)
    n = len(yt)
    use_amp = amp and dev == "cuda"
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = loss_fn(model(Xt[idx]).float(), yt[idx])
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def predict_proba(model, X, device, bs=256):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.as_tensor(X[i:i + bs], dtype=torch.float32, device=device)
        out.append(torch.softmax(model(xb).float(), dim=1).cpu().numpy())
    P = np.concatenate(out).astype(np.float64)
    return P / P.sum(axis=1, keepdims=True)


def metrics(y, P):
    pred = P.argmax(1)
    if P.shape[1] == 2:
        auc = roc_auc_score(y, P[:, 1])
    else:
        auc = roc_auc_score(y, P, multi_class="ovr", labels=list(range(P.shape[1])))
    return {"acc": float(accuracy_score(y, pred)), "bal_acc": float(balanced_accuracy_score(y, pred)),
            "auc": float(auc), "n": int(len(y))}


def evaluate(model, X, y):
    return metrics(y, predict_proba(model, X, DEVICE))


def euclidean_align(X):
    """He & Wu 2019: whiten one subject/session with its own mean covariance.

    Uses only UNLABELLED trials of that subject/session, never labels.
    """
    X = X.astype(np.float64)
    C = np.mean(np.einsum("nct,ndt->ncd", X, X), axis=0) / X.shape[2]
    vals, vecs = np.linalg.eigh(C)
    vals = np.maximum(vals, 1e-10 * vals.max())
    R = vecs @ np.diag(vals ** -0.5) @ vecs.T
    return np.einsum("cd,ndt->nct", R, X).astype(np.float32)


def size_kb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return round(buf.tell() / 1024, 1)


def _latency_ms(model, x1, reps=30):
    torch.set_num_threads(1)
    with torch.no_grad():
        for _ in range(3):
            model(x1)
        t0 = time.perf_counter()
        for _ in range(reps):
            model(x1)
    return round((time.perf_counter() - t0) / reps * 1000, 2)


def _static_int8(model, X_calib):
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    torch.backends.quantized.engine = "fbgemm"
    example = (torch.as_tensor(X_calib[:1], dtype=torch.float32),)
    prepared = prepare_fx(model, get_default_qconfig_mapping("fbgemm"), example)
    with torch.no_grad():
        for i in range(0, len(X_calib), 64):
            prepared(torch.as_tensor(X_calib[i:i + 64], dtype=torch.float32))
    return convert_fx(prepared)


def _dynamic_int8(model):
    return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


def quant_report(model, X_train, X_test, y_test, mode="static", seed=0, n_calib=512):
    """Post-training int8 quantization on CPU; fp32 and int8 both evaluated on CPU."""
    threads = torch.get_num_threads()
    fp = copy.deepcopy(model).cpu().eval()
    rng = np.random.default_rng(seed)
    calib = X_train[rng.choice(len(X_train), size=min(n_calib, len(X_train)), replace=False)]
    r = {"fp32": metrics(y_test, predict_proba(fp, X_test, "cpu")), "fp32_kb": size_kb(fp)}
    q = None
    if mode == "static":
        try:
            q = _static_int8(copy.deepcopy(fp), calib)
            r["method"] = "static PTQ int8 (FX, fbgemm, 512 calib trials)"
        except Exception as e:
            r["static_error"] = repr(e)[:300]
    if q is None:
        q = _dynamic_int8(copy.deepcopy(fp))
        r["method"] = "dynamic PTQ int8 (nn.Linear weights)"
    r["int8"] = metrics(y_test, predict_proba(q, X_test, "cpu"))
    r["int8_kb"] = size_kb(q)
    x1 = torch.as_tensor(X_test[:1], dtype=torch.float32)
    r["fp32_ms_1thread"] = _latency_ms(fp, x1)
    r["int8_ms_1thread"] = _latency_ms(q, x1)
    torch.set_num_threads(threads)
    return r
