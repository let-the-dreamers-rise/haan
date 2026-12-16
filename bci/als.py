"""ALS P300 (BNCI2014_008) with a causal online pipeline P, built from the raw .mat files.

P (identical in training and in the browser demo):
  raw microvolts at 256 Hz, 8 EEG channels in file order
  -> causal 4th-order Butterworth band-pass 1-20 Hz (SOS), sosfilt over the whole
     continuous run from zero initial state
  -> for each flash onset sample t: samples [t, t+205), keep every 2nd (103 samples, 128 Hz)
  -> multiply by 0.01; no baseline correction.
The raw file also gives the row/column code (1-12) of every flash and the character index.
"""
import os

import numpy as np

FS = 256
EPOCH_LEN = 205
DECIM = 2
SCALE = 0.01
BAND = (1.0, 20.0)


def sos_coeffs():
    from scipy.signal import butter

    return butter(4, list(BAND), btype="band", fs=FS, output="sos")


def onsets_of(code_signal):
    a = np.asarray(code_signal).ravel()
    return np.flatnonzero((a[1:] > 0) & (a[:-1] == 0)) + 1


def epochs_from_filtered(F, onsets):
    """F: (n_samples, C) filtered signal -> (n, C, 103) scaled epochs."""
    idx = onsets[:, None] + np.arange(0, EPOCH_LEN, DECIM)[None, :]
    return (F[idx].transpose(0, 2, 1) * SCALE).astype(np.float32)


def load_mat(subject):
    import scipy.io
    from moabb.datasets import BNCI2014_008

    path = BNCI2014_008().data_path(subject)[0]
    m = scipy.io.loadmat(path, struct_as_record=False, squeeze_me=True)["data"]
    return path, m


def build_als_cache(out_dir):
    from scipy.signal import sosfilt

    os.makedirs(out_dir, exist_ok=True)
    ep_path = os.path.join(out_dir, "als_p2.npz")
    raw_path = os.path.join(out_dir, "als_raw2.npz")
    if os.path.exists(ep_path) and os.path.exists(raw_path):
        return "cached"
    sos = sos_coeffs()
    arrays, raws, info = {}, {}, {}
    for s in range(1, 9):
        path, m = load_mat(s)
        X = np.asarray(m.X, dtype=np.float64)  # (n_samples, 8), microvolts
        on = onsets_of(m.y_stim)
        code = np.asarray(m.y_stim).ravel()[on].astype(np.int64)
        y = (np.asarray(m.y).ravel()[on] == 2).astype(np.int64)  # 1 NonTarget, 2 Target
        trial = np.asarray(m.trial).ravel().astype(np.int64)
        per_char = len(on) // len(trial)
        if per_char * len(trial) == len(on):  # 10 sequences x 12 flashes per character
            char = np.arange(len(on)) // per_char
        else:  # the first flash of a character comes slightly before its trial marker
            char = np.searchsorted(trial - 64, on, side="right") - 1
        F = sosfilt(sos, X, axis=0)
        arrays[f"{s}|X"] = epochs_from_filtered(F, on)
        for k, v in (("y", y), ("code", code), ("char", char), ("onset", on)):
            arrays[f"{s}|{k}"] = v
        raws[f"{s}|raw"] = X.astype(np.float32)
        raws[f"{s}|trial"] = trial
        info[s] = {"file": os.path.basename(str(path)), "n_samples": int(len(X)), "n_flash": int(len(on)),
                   "n_target": int(y.sum()), "n_char": int(len(trial)),
                   "soa_samples": float(np.median(np.diff(on))),
                   "char_period_samples": float(np.median(np.diff(trial))),
                   "channels": [str(c) for c in np.atleast_1d(m.channels)]}
    np.savez(ep_path, **arrays)
    np.savez(raw_path, **raws)
    return info


def load_als(out_dir, raw=False):
    from .data import load_cached

    return load_cached(out_dir, "als_raw2" if raw else "als_p2")
