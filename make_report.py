"""Turn results/*.json into markdown tables (results/tables.md). Pure stdlib.

    python make_report.py [results_dir]
"""
import json
import os
import statistics as st
import sys

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load(part):
    p = os.path.join(RES, f"{part}.json")
    if not os.path.exists(p):
        return []
    rows = json.load(open(p))
    return [r for r in rows if "error" not in r]


def errors():
    out = []
    for f in sorted(os.listdir(RES)):
        if f.endswith(".json") and f != "prep_report.json":
            for r in json.load(open(os.path.join(RES, f))):
                if "error" in r:
                    out.append(f"{f}: {r['error']}")
    return out


def ms(vals, pct=True):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    k = 100 if pct else 1
    m = st.mean(vals) * k
    s = st.stdev(vals) * k if len(vals) > 1 else 0.0
    return f"{m:.1f} ± {s:.1f}" if pct else f"{m:.3f} ± {s:.3f}"


def f(v, pct=True):
    return "n/a" if v is None else (f"{v * 100:.1f}" if pct else f"{v:.3f}")


def seed_mean(records, key, metric):
    vals = [r[key][metric] for r in records if key in r]
    return st.mean(vals) if vals else None


def mi_table(n):
    eeg = {r["subject"]: r["records"] for r in load(f"mi{n}_eegnet")}
    cbr = {r["subject"]: r["records"][0] for r in load(f"mi{n}_cbramod")}
    subs = sorted(set(eeg) | set(cbr))
    cols = [("within", "EEGNet calibrated (own session T)"), ("loso", "EEGNet zero-cal (LOSO)"),
            ("loso_ea", "EEGNet zero-cal + EA"), ("loso_cbramod", "CBraMod pretrained zero-cal"),
            ("loso_cbramod_scratch", "CBraMod no-pretrain zero-cal")]
    lines = [f"Accuracy % on the held-out subject's session E (chance {100 / n:.0f}%). EEGNet = mean of seeds {sorted({r['seed'] for v in eeg.values() for r in v})}; CBraMod = seed 0.", "",
             "| Subject | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    acc = {c[0]: [] for c in cols}
    auc = {c[0]: [] for c in cols}
    for s in subs:
        row = []
        for key, _ in cols:
            src = eeg.get(s, []) if not key.startswith("loso_cbramod") else ([cbr[s]] if s in cbr else [])
            a, u = seed_mean(src, key, "acc"), seed_mean(src, key, "auc")
            if a is not None:
                acc[key].append(a)
                auc[key].append(u)
            row.append(f(a))
        lines.append(f"| S{s} | " + " | ".join(row) + " |")
    lines.append("| **mean ± sd (acc %)** | " + " | ".join(f"**{ms(acc[k])}**" for k, _ in cols) + " |")
    lines.append("| mean ± sd (AUC) | " + " | ".join(ms(auc[k], False) for k, _ in cols) + " |")
    # seed spread of the subject-mean (EEGNet only)
    seeds = sorted({r["seed"] for v in eeg.values() for r in v})
    spread = []
    for key in ("within", "loso", "loso_ea"):
        per_seed = [st.mean([r[key]["acc"] for v in eeg.values() for r in v if r["seed"] == sd]) for sd in seeds]
        spread.append(f"{key}: " + ", ".join(f"{x * 100:.1f}" for x in per_seed))
    lines += ["", "Subject-mean accuracy per EEGNet seed: " + "; ".join(spread)]
    gaps = {k: (st.mean(acc[k]) - st.mean(acc["within"])) * 100 for k in acc if acc[k] and acc["within"]}
    lines.append("Zero-cal minus calibrated EEGNet (points; negative = zero-cal worse): " + ", ".join(f"{k} {v:+.1f}" for k, v in gaps.items() if k != "within"))
    return "\n".join(lines)


def p300_table(name):
    rows = [r["records"][0] for r in load(f"p300_{name}")]
    if not rows:
        return f"(no results for {name})"
    rows.sort(key=lambda r: r["subject"])
    cols = [("riemann_within", "xDAWN+Riemann calibrated"), ("riemann_loso", "xDAWN+Riemann zero-cal"),
            ("eegnet_within", "EEGNet calibrated"), ("eegnet_loso", "EEGNet zero-cal"),
            ("eegnet_loso_ea", "EEGNet zero-cal + EA")]
    lines = ["Single-epoch target vs non-target, test = second (chronological) half of each subject's epochs. Cell = AUC / balanced acc %. Chance: AUC 0.500, bal-acc 50%.", "",
             "| Subject | n test (target %) | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 2) + "|"]
    agg = {k: ([], []) for k, _ in cols}
    for r in rows:
        cells = []
        for key, _ in cols:
            src = r if key.startswith("riemann") else None
            if src is not None:
                m = r.get(key)
                u, b = (m["auc"], m["bal_acc"]) if m else (None, None)
            else:
                u, b = seed_mean(r["seeds"], key, "auc"), seed_mean(r["seeds"], key, "bal_acc")
            if u is not None:
                agg[key][0].append(u)
                agg[key][1].append(b)
            cells.append(f"{f(u, False)} / {f(b)}")
        lines.append(f"| S{r['subject']} | {r['n_test']} ({r['test_target_rate'] * 100:.0f}%) | " + " | ".join(cells) + " |")
    lines.append("| **mean ± sd** | | " + " | ".join(f"**{ms(agg[k][0], False)}** / {ms(agg[k][1])}" for k, _ in cols) + " |")
    return "\n".join(lines)


def eog_table():
    rows = {r["subject"]: r["records"] for r in load("mi2_eog_control")}
    if not rows:
        return "(not run)"
    keys = [f"{v}_{m}" for v in ("eeg", "eog_only", "eeg_eog_regressed") for m in ("within", "loso")]
    lines = ["2-class left/right, accuracy % on session E (chance 50%), mean of 3 seeds. Epoched directly with MNE so the 3 EOG channels are kept.", "",
             "| Subject | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    agg = {k: [] for k in keys}
    for s in sorted(rows):
        cells = []
        for k in keys:
            v = seed_mean(rows[s], k, "acc")
            agg[k].append(v)
            cells.append(f(v))
        lines.append(f"| S{s} | " + " | ".join(cells) + " |")
    lines.append("| **mean ± sd** | " + " | ".join(f"**{ms(agg[k])}**" for k in keys) + " |")
    return "\n".join(lines)


def quant_table():
    specs = [("mi2_eegnet", "quant_loso", "MI 2-class EEGNet zero-cal"), ("mi2_eegnet", "quant_loso_ea", "MI 2-class EEGNet zero-cal+EA"),
             ("mi4_eegnet", "quant_loso", "MI 4-class EEGNet zero-cal"), ("mi4_eegnet", "quant_loso_ea", "MI 4-class EEGNet zero-cal+EA"),
             ("mi2_cbramod", "quant_loso_cbramod", "MI 2-class CBraMod zero-cal"), ("mi4_cbramod", "quant_loso_cbramod", "MI 4-class CBraMod zero-cal"),
             ("p300_BNCI2014_008", "quant_eegnet_loso", "P300 ALS EEGNet zero-cal"), ("p300_BNCI2014_009", "quant_eegnet_loso", "P300 BNCI2014_009 EEGNet zero-cal")]
    lines = ["Post-training int8 on CPU, seed 0, every held-out subject. Metric: accuracy % (MI) or AUC (P300).", "",
             "| Model | Method | fp32 | int8 | int8 - fp32 (mean, worst subject) | fp32 KB | int8 KB | fp32 ms | int8 ms (1 CPU thread, 1 trial) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for part, key, label in specs:
        qs = []
        for r in load(part):
            for rec in r["records"]:
                cand = [rec.get(key)] if key in rec else [sd.get(key) for sd in rec.get("seeds", []) if key in sd]
                qs += [q for q in cand if q]
        if not qs:
            continue
        metric = "auc" if part.startswith("p300") else "acc"
        pct = metric == "acc"
        fp = [q["fp32"][metric] for q in qs]
        i8 = [q["int8"][metric] for q in qs]
        d = [b - a for a, b in zip(fp, i8)]
        k = 100 if pct else 1
        meth = sorted({q["method"].split(" (")[0] for q in qs})
        lines.append(f"| {label} | {', '.join(meth)} | {ms(fp, pct)} | {ms(i8, pct)} | {st.mean(d) * k:+.2f}, {min(d) * k:+.2f} | "
                     f"{st.mean([q['fp32_kb'] for q in qs]):.1f} | {st.mean([q['int8_kb'] for q in qs]):.1f} | "
                     f"{st.mean([q['fp32_ms_1thread'] for q in qs]):.2f} | {st.mean([q['int8_ms_1thread'] for q in qs]):.2f} |")
        errs = sorted({q.get("static_error") for q in qs if q.get("static_error")})
        if errs:
            lines.append(f"| ^ static PTQ failed, fell back to dynamic: {errs[0][:150]} | | | | | | | | |")
    return "\n".join(lines)


def runtime():
    tot, lines = 0.0, []
    for fn in sorted(os.listdir(RES)):
        if fn.endswith(".json") and fn != "prep_report.json":
            w = [r.get("wall_s", 0) for r in json.load(open(os.path.join(RES, fn)))]
            tot += sum(w)
            lines.append(f"{fn[:-5]}: {len(w)} jobs, {sum(w) / 3600:.2f} GPU-h (max job {max(w) / 60:.1f} min)")
    return "\n".join(lines) + f"\nTOTAL GPU container time: {tot / 3600:.2f} h"


if __name__ == "__main__":
    parts = ["## E1 motor imagery, 2-class (left vs right hand = yes/no)", mi_table(2),
             "## E1 control: eye-movement (EOG) confound, 2-class", eog_table(),
             "## E1 motor imagery, 4-class", mi_table(4),
             "## E2 P300, BNCI2014_008 (8 ALS patients)", p300_table("BNCI2014_008"),
             "## E2 P300, BNCI2014_009 (10 healthy)", p300_table("BNCI2014_009"),
             "## E3 int8 quantization", quant_table(),
             "## Runtime", runtime(), "## Job errors", "\n".join(errors()) or "none"]
    text = "\n\n".join(parts) + "\n"
    open(os.path.join(RES, "tables.md"), "w", encoding="utf-8").write(text)
    print(text)
