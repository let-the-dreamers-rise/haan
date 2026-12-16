"""Unsupervised (label-free) adaptation of a zero-calibration model to a new user.

Every method only sees the first n trials of the new user's UNLABELLED stream, in
chronological order, and is scored on later trials it never adapted on.
"""
import copy

import numpy as np
import torch
import torch.nn as nn

from .train import DEVICE, balanced_weights, fit


def ea_ref(X):
    """Inverse square root of the mean trial covariance (Euclidean alignment reference)."""
    X = X.astype(np.float64)
    C = np.mean(np.einsum("nct,ndt->ncd", X, X), axis=0) / X.shape[2]
    vals, vecs = np.linalg.eigh(C)
    vals = np.maximum(vals, 1e-10 * vals.max())
    return vecs @ np.diag(vals ** -0.5) @ vecs.T


def ea_apply(R, X):
    return np.einsum("cd,ndt->nct", R, X.astype(np.float64)).astype(np.float32)


def _bn(m):
    return [x for x in m.modules() if isinstance(x, nn.modules.batchnorm._BatchNorm)]


def adabn(model, X, bs=64):
    """Replace BatchNorm statistics with those of the new user's unlabelled trials."""
    m = copy.deepcopy(model).to(DEVICE).eval()
    if len(X) < 2:
        return m
    for b in _bn(m):
        b.reset_running_stats()
        b.momentum = None  # cumulative average over batches
        b.train()
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = X[i:i + bs]
            if len(xb) >= 2:
                m(torch.as_tensor(xb, dtype=torch.float32, device=DEVICE))
    return m.eval()


def im_adapt(model, X, prior, bs=16, lr=1e-3, lam=1.0):
    """AdaBN, then one chronological pass of information maximisation on BN affine
    parameters: minimise prediction entropy + KL(batch-mean prediction || class prior).
    The prior is the training class balance (1/6 targets for P300), not the user's labels."""
    m = adabn(model, X)
    if len(X) < 2:
        return m
    params = [p for b in _bn(m) for p in (b.weight, b.bias)]
    for p in m.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    pri = torch.as_tensor(prior, dtype=torch.float32, device=DEVICE)
    Xt = torch.as_tensor(X, dtype=torch.float32, device=DEVICE)
    m.eval()
    for i in range(0, len(X), bs):
        xb = Xt[i:i + bs]
        if len(xb) < 2:
            continue
        p = torch.softmax(m(xb), dim=1)
        ent = -(p * torch.log(p + 1e-8)).sum(1).mean()
        pbar = p.mean(0)
        kl = (pbar * (torch.log(pbar + 1e-8) - torch.log(pri))).sum()
        opt.zero_grad(set_to_none=True)
        (ent + lam * kl).backward()
        opt.step()
    for p in m.parameters():
        p.requires_grad_(True)
    return m.eval()


def fewshot(model, X, y, n_classes, seed, epochs=20, lr=3e-4):
    """REFERENCE ONLY (uses labels): fine-tune the zero-cal model on n labelled trials."""
    if len(np.unique(y)) < n_classes:
        return None
    m = copy.deepcopy(model)
    return fit(m, X, y, epochs, lr, seed, bs=32, class_weight=balanced_weights(y, n_classes))
