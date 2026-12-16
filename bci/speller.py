"""Turn single-flash P300 scores into selections: yes/no and the full 6x6 speller."""
import math

import numpy as np


def wolpaw_bits(p, n):
    if p <= 1.0 / n:
        return 0.0
    if p >= 1.0:
        return math.log2(n)
    return math.log2(n) + p * math.log2(p) + (1 - p) * math.log2((1 - p) / (n - 1))


def _per_char(scores, y, code, char, chars):
    """For each character: (cumulative score per code after k reps [k, 12], target row, target col)."""
    out = []
    for c in chars:
        m = char == c
        s, cd, yy = scores[m], code[m], y[m]
        tgt = sorted(set(cd[yy == 1].tolist()))
        rows = [t for t in tgt if t <= 6]
        cols = [t for t in tgt if t > 6]
        if len(rows) != 1 or len(cols) != 1:
            continue
        reps = min(int(np.sum(cd == k)) for k in range(1, 13))
        cum = np.zeros((reps, 12))
        for k in range(1, 13):
            v = s[cd == k][:reps]
            cum[:, k - 1] = np.cumsum(v)
        out.append((cum, rows[0], cols[0]))
    return out


def speller_curves(scores, y, code, char, chars, soa_s, pause_s, kmax=10):
    """Selection accuracy vs number of repetitions k, for
    (a) yes/no: target row (col) vs each other row (col) of the same character, sums of k flashes;
    (b) 6x6 speller: argmax row x argmax col."""
    per = _per_char(scores, y, code, char, chars)
    res = {"n_chars": len(per), "k": [], "yesno_acc": [], "char_acc": [], "yesno_bpm": [], "char_bpm": [],
           "yesno_s_per_sel": [], "char_s_per_sel": []}
    if not per:
        return res
    kk = min(kmax, min(p[0].shape[0] for p in per))
    for k in range(1, kk + 1):
        yn, ch = [], []
        for cum, r, c in per:
            v = cum[k - 1]
            for tgt, group in ((r, range(1, 7)), (c, range(7, 13))):
                for other in group:
                    if other != tgt:
                        d = v[tgt - 1] - v[other - 1]
                        yn.append(1.0 if d > 0 else (0.5 if d == 0 else 0.0))
            rr = int(np.argmax(v[:6])) + 1
            cc = int(np.argmax(v[6:])) + 7
            ch.append(float(rr == r and cc == c))
        p_yn, p_ch = float(np.mean(yn)), float(np.mean(ch))
        t_yn = 2 * k * soa_s + pause_s  # two options, k flashes each
        t_ch = 12 * k * soa_s + pause_s
        res["k"].append(k)
        res["yesno_acc"].append(p_yn)
        res["char_acc"].append(p_ch)
        res["yesno_s_per_sel"].append(t_yn)
        res["char_s_per_sel"].append(t_ch)
        res["yesno_bpm"].append(wolpaw_bits(p_yn, 2) * 60 / t_yn)
        res["char_bpm"].append(wolpaw_bits(p_ch, 36) * 60 / t_ch)
    return res


def log_odds(P):
    P = np.clip(P, 1e-7, 1 - 1e-7)
    return np.log(P[:, 1]) - np.log(P[:, 0])
