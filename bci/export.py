"""ONNX export, int8 (QDQ) quantization, on-device cost estimate and the browser-demo files."""
import copy
import json
import os
import tempfile

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from .als import DECIM, EPOCH_LEN, FS, SCALE, sos_coeffs

ATTRIBUTION = ("Dataset BNCI2014_008 (P300 speller, 8 ALS patients), Riccio et al. 2013, "
               "Front. Hum. Neurosci., doi 10.3389/fnhum.2013.00732, Fondazione Santa Lucia, "
               "distributed by BNCI Horizon 2020 under CC BY-NC-ND 4.0. Format converted only "
               "(float64 -> float32, .mat -> .bin), no changes to the signal values.")


class TargetScore(nn.Module):
    """Wraps a 2-class model; outputs one value per trial: target logit minus non-target logit."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        z = self.model(x)
        return z[:, 1:2] - z[:, 0:1]


@torch.no_grad()
def torch_scores(model, X):
    m = TargetScore(copy.deepcopy(model).cpu().eval()).eval()
    return m(torch.as_tensor(X, dtype=torch.float32))[:, 0].numpy().astype(np.float64)


def to_onnx_bytes(model, n_ch, n_t):
    m = TargetScore(copy.deepcopy(model).cpu().eval()).eval()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.onnx")
        torch.onnx.export(m, (torch.zeros(1, n_ch, n_t),), p, input_names=["x"], output_names=["logit"],
                          opset_version=17, do_constant_folding=True, dynamo=False)
        return open(p, "rb").read()


def ort_scores(onnx_bytes, X):
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    return np.array([sess.run(None, {"x": X[i:i + 1].astype(np.float32)})[0][0, 0]
                     for i in range(len(X))], dtype=np.float64)


def int8_qdq(onnx_bytes, X_calib):
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                          quantize_static)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"x": X_calib[i:i + 1].astype(np.float32)} for i in range(len(X_calib))])

        def get_next(self):
            return next(self.it, None)

    with tempfile.TemporaryDirectory() as d:
        fp, qp = os.path.join(d, "fp.onnx"), os.path.join(d, "q.onnx")
        open(fp, "wb").write(onnx_bytes)
        quantize_static(fp, qp, Reader(), quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
        return open(qp, "rb").read()


def model_cost(model, n_ch, n_t):
    """MACs, parameters and peak activation memory from the graph (batch 1)."""
    m = copy.deepcopy(model).cpu().eval()
    macs, acts, hooks = [0], [], []

    def hook(mod, inp, out):
        if isinstance(mod, nn.Conv2d):
            macs[0] += out.numel() * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
        elif isinstance(mod, nn.Linear):
            macs[0] += mod.in_features * mod.out_features
        acts.append(inp[0].numel() + out.numel())

    for mod in m.modules():
        if len(list(mod.children())) == 0:
            hooks.append(mod.register_forward_hook(hook))
    with torch.no_grad():
        m(torch.zeros(1, n_ch, n_t))
    for h in hooks:
        h.remove()
    params = sum(p.numel() for p in m.parameters())
    mac = macs[0]
    return {"macs": int(mac), "params": int(params), "weights_kb_int8": round(params / 1024, 1),
            "weights_kb_fp32": round(params * 4 / 1024, 1),
            "peak_activation_kb_int8": round(max(acts) / 1024, 1),
            "peak_activation_kb_fp32": round(max(acts) * 4 / 1024, 1),
            "est_ms_per_flash_cortex_m4_64mhz": [round(mac / (0.5 * 64e6) * 1000, 2),
                                                  round(mac / (0.25 * 64e6) * 1000, 2)],
            "assumption": "CMSIS-NN int8 at 0.25-0.5 MAC/cycle on Cortex-M4/M33 @ 64 MHz"}


def biquad_sosfilt(sos, x):
    """Plain per-sample transposed direct-form-II loop, the same arithmetic JS will run.
    x: (n_samples, C) float64."""
    y = np.asarray(x, dtype=np.float64)
    for b0, b1, b2, _a0, a1, a2 in sos:
        z1 = np.zeros(y.shape[1])
        z2 = np.zeros(y.shape[1])
        out = np.empty_like(y)
        for n in range(len(y)):
            xn = y[n]
            yn = b0 * xn + z1
            z1 = b1 * xn - a1 * yn + z2
            z2 = b2 * xn - a2 * yn
            out[n] = yn
        y = out
    return y


def build_demo(subject, raw, ep, h, channels, src_file, onnx_bytes, model, seg_s=90, lead_s=10):
    """One continuous VERBATIM raw segment from the held-out test half + its event list,
    then an independent numpy/onnxruntime check of the whole browser pipeline."""
    on, y, code, char = ep["onset"], ep["y"], ep["code"], ep["char"]
    idx = np.arange(len(on))
    test_chars = [c for c in np.unique(char) if idx[char == c].min() >= h]
    first = int(on[char == test_chars[0]][0])
    start = max(first - lead_s * FS, 0)
    end = min(start + seg_s * FS, len(raw))
    sel = (idx >= h) & (on >= first) & (on + EPOCH_LEN <= end)
    seg = np.ascontiguousarray(raw[start:end].T.astype(np.float32))  # (C, Ns), verbatim values
    sos = sos_coeffs()
    meta = {"subject": int(subject), "fs": FS, "channels": channels, "n_samples": int(seg.shape[1]),
            "unit": "uV", "layout": "float32 little-endian, C-order [C, n_samples]",
            "source": {"file": src_file, "sample_offset": int(start)},
            "events": [{"s": int(on[i] - start), "target": int(y[i]), "code": int(code[i])} for i in idx[sel]],
            "code_names": ["Row1", "Row2", "Row3", "Row4", "Row5", "Row6",
                           "Col1", "Col2", "Col3", "Col4", "Col5", "Col6"],
            "sos": [[float(v) for v in row] for row in sos], "filter": "causal, zero initial state at sample 0",
            "epoch_len": EPOCH_LEN, "decim": DECIM, "scale": SCALE, "input_shape": [1, len(channels), 103],
            "output": "logit: [1,1] = target logit minus non-target logit (log-odds that the flash is the attended one)",
            "attribution": ATTRIBUTION}
    bin_bytes = seg.astype("<f4").tobytes(order="C")
    # --- independent check: read back only the bytes + json, like the browser will ---
    back = np.frombuffer(bin_bytes, dtype="<f4").reshape(seg.shape)
    F = biquad_sosfilt(meta["sos"], back.T.astype(np.float64))
    ev_s = np.array([e["s"] for e in meta["events"]])
    ev_y = np.array([e["target"] for e in meta["events"]])
    Xd = (F[ev_s[:, None] + np.arange(0, EPOCH_LEN, DECIM)[None, :]].transpose(0, 2, 1) * SCALE).astype(np.float32)
    s_demo = ort_scores(onnx_bytes, Xd)
    s_train = torch_scores(model, ep["X"][sel])  # training pipeline (whole run filtered, float64)
    check = {"n_events": int(len(ev_s)), "n_target": int(ev_y.sum()),
             "max_abs_diff_demo_vs_training_pipeline": float(np.max(np.abs(s_demo - s_train))),
             "median_abs_diff": float(np.median(np.abs(s_demo - s_train))),
             "auc_demo_pipeline": float(roc_auc_score(ev_y, s_demo)),
             "auc_training_pipeline": float(roc_auc_score(ev_y, s_train))}
    return meta, bin_bytes, check
