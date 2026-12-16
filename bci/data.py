"""Dataset download + preprocessing into small npz caches.

MI  : BNCI2014_001 (BCI Competition IV-2a), 22 ch, CAR, 0.3-40 Hz, 0-4 s after cue,
      resampled to 200 Hz (800 samples = 4 CBraMod patches). Units: microvolts.
P300: BNCI2014_008 (8 ALS patients) and BNCI2014_009 (10 healthy), 1-24 Hz,
      0-0.8 s after flash, resampled to 128 Hz. Units: microvolts.
"""
import json
import os

import numpy as np

MI_FS = 200
MI_SAMPLES = 800
MI_CLASSES = {2: ["left_hand", "right_hand"], 4: ["feet", "left_hand", "right_hand", "tongue"]}


def _to_uv(X):
    X = np.asarray(X, dtype=np.float32)
    if np.median(np.abs(X)) < 1e-2:  # moabb returns volts
        X = X * 1e6
    return X


def _car(X):
    return X - X.mean(axis=1, keepdims=True)


def _build_mi(n_classes, path):
    from moabb.datasets import BNCI2014_001
    from moabb.paradigms import LeftRightImagery, MotorImagery

    kw = dict(fmin=0.3, fmax=40.0, tmin=0.0, tmax=4.0, resample=MI_FS)
    par = LeftRightImagery(**kw) if n_classes == 2 else MotorImagery(n_classes=4, **kw)
    ds = BNCI2014_001()
    classes = MI_CLASSES[n_classes]
    arrays, info = {}, {}
    for s in ds.subject_list:
        X, y, meta = par.get_data(ds, subjects=[s])
        X = _car(_to_uv(X))[:, :, :MI_SAMPLES]
        assert X.shape[2] == MI_SAMPLES, X.shape
        yi = np.array([classes.index(v) for v in y], dtype=np.int64)
        sessions = sorted(meta.session.unique())
        assert len(sessions) == 2, sessions
        for key, sess in (("T", sessions[0]), ("E", sessions[1])):
            m = (meta.session == sess).values
            arrays[f"{s}|X{key}"] = X[m]
            arrays[f"{s}|y{key}"] = yi[m]
        info[s] = {"sessions": [str(v) for v in sessions], "n": int(len(yi)), "shape": list(X.shape)}
    np.savez(path, **arrays)
    return info


def _build_mi_eog(path, n_classes=2):
    """MI with the 3 EOG channels kept (moabb's paradigm drops them).
    Same filter/window/rate as _build_mi, epoched directly with MNE from moabb raws."""
    import mne
    from moabb.datasets import BNCI2014_001

    ds = BNCI2014_001()
    ev_map = {ds.event_id[name]: i for i, name in enumerate(MI_CLASSES[n_classes])}
    arrays, info = {}, {}
    for s in ds.subject_list:
        sessions = ds.get_data(subjects=[s])[s]
        names = sorted(sessions)
        for key, sess in (("T", names[0]), ("E", names[1])):
            Xs, Os, ys = [], [], []
            for run in sorted(sessions[sess]):
                raw = sessions[sess][run].copy().load_data()
                events = mne.find_events(raw, stim_channel="stim", shortest_event=0, verbose=False)
                events = events[np.isin(events[:, 2], list(ev_map))]
                if len(events) == 0:
                    continue
                raw.filter(0.3, 40.0, picks=["eeg", "eog"], verbose=False)
                ep = mne.Epochs(raw, events, tmin=0.0, tmax=4.0, baseline=None,
                                picks=["eeg", "eog"], preload=True, verbose=False)
                ep.resample(MI_FS, verbose=False)
                d = _to_uv(ep.get_data())
                eeg = mne.pick_types(ep.info, eeg=True)
                eog = mne.pick_types(ep.info, eeg=False, eog=True)
                Xs.append(_car(d[:, eeg, :MI_SAMPLES]))
                Os.append(d[:, eog, :MI_SAMPLES])
                ys.append(np.array([ev_map[c] for c in ep.events[:, 2]], dtype=np.int64))
            arrays[f"{s}|X{key}"] = np.concatenate(Xs)
            arrays[f"{s}|O{key}"] = np.concatenate(Os)
            arrays[f"{s}|y{key}"] = np.concatenate(ys)
        info[s] = {k: list(arrays[f"{s}|{k}"].shape) for k in ("XT", "OT", "XE", "OE")}
    np.savez(path, **arrays)
    return info


def _build_p300(name, path):
    from moabb import datasets as mds
    from moabb.paradigms import P300

    ds = getattr(mds, name)()
    par = P300(fmin=1.0, fmax=24.0, tmin=0.0, tmax=0.8, resample=128)
    arrays, info = {}, {}
    for s in ds.subject_list:
        X, y, meta = par.get_data(ds, subjects=[s])
        X = _to_uv(X)
        yi = (np.asarray(y) == "Target").astype(np.int64)
        # keep chronological order (session, run, epoch order as returned by moabb)
        arrays[f"{s}|X"] = X
        arrays[f"{s}|y"] = yi
        info[s] = {"n": int(len(yi)), "n_target": int(yi.sum()), "shape": list(X.shape),
                   "sessions": sorted(str(v) for v in meta.session.unique()),
                   "runs": sorted(str(v) for v in meta.run.unique())}
    np.savez(path, **arrays)
    return info


def build_cache(out_dir):
    """Download + preprocess everything once. Returns a dict of info / errors."""
    os.makedirs(out_dir, exist_ok=True)
    report = {}
    jobs = [("mi2", lambda p: _build_mi(2, p)), ("mi4", lambda p: _build_mi(4, p)),
            ("mi2_eog", _build_mi_eog), ("mi4_eog", lambda p: _build_mi_eog(p, 4)),
            ("p300_BNCI2014_008", lambda p: _build_p300("BNCI2014_008", p)),
            ("p300_BNCI2014_009", lambda p: _build_p300("BNCI2014_009", p))]
    for key, fn in jobs:
        path = os.path.join(out_dir, f"{key}.npz")
        if os.path.exists(path):
            report[key] = "cached"
            continue
        try:
            report[key] = fn(path)
        except Exception as e:  # report, keep going with the other datasets
            report[key] = {"error": repr(e)[:500]}
    with open(os.path.join(out_dir, "build_report.json"), "w") as f:
        json.dump(report, f, indent=1, default=str)
    return report


def load_cached(out_dir, key):
    """Return {subject: {field: array}} from a cache file."""
    z = np.load(os.path.join(out_dir, f"{key}.npz"))
    out = {}
    for k in z.files:
        s, field = k.split("|")
        out.setdefault(int(s), {})[field] = z[k]
    return out
