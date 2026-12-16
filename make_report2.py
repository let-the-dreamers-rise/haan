"""results2/*.json -> results2/tables2.md (stdlib only).   python make_report2.py"""
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
R2 = os.path.join(HERE, "results2")
R1 = os.path.join(HERE, "results")
METHODS = [("none", "zero-cal, no adaptation"), ("adabn", "+AdaBN"), ("adabn_im", "+AdaBN+InfoMax"),
           ("ea", "+online EA"), ("ea_adabn", "+online EA+AdaBN"),
           ("fewshot_labelled", "REFERENCE: fine-tune with n LABELLED trials")]


def load(path):
    return json.load(open(path)) if os.path.exists(path) else []


def ms(v, pct):
    v = [x for x in v if x is not None]
    if not v:
        return "n/a"
    k = 100 if pct else 1
    m, s = st.mean(v) * k, (st.stdev(v) * k if len(v) > 1 else 0.0)
    return f"{m:.1f} ± {s:.1f}" if pct else f"{m:.3f} ± {s:.3f}"


def subj_mean(row, fn):
    vals = [fn(rec) for rec in row["records"]]
    vals = [v for v in vals if v is not None]
    return st.mean(vals) if vals else None


def curve_table(rows, metric, pct, unit_s, unit_name):
    cps = list(rows[0]["records"][0]["curves"].keys())
    lines = ["| unlabelled trials n | " + unit_name + " | " + " | ".join(m[1] for m in METHODS) + " |",
             "|---" * (len(METHODS) + 2) + "|"]
    for n in cps:
        cells = []
        for key, _ in METHODS:
            v = [subj_mean(r, lambda rec: rec["curves"][n].get(key, {}).get(metric)) for r in rows]
            cells.append(ms(v, pct))
        lines.append(f"| {n} | {int(n) * unit_s / 60:.1f} | " + " | ".join(cells) + " |")
    cal = [subj_mean(r, lambda rec: rec["calibrated"][metric]) for r in rows]
    lines.append(f"| calibrated (all labelled) | | **{ms(cal, pct)}** | | | | | |")
    last = cps[-1]
    z = st.mean([subj_mean(r, lambda rec: rec["curves"]["0"]["none"][metric]) for r in rows])
    c = st.mean(cal)
    gaps = []
    for key, name in METHODS[1:5]:
        v = [subj_mean(r, lambda rec: rec["curves"][last].get(key, {}).get(metric)) for r in rows]
        v = [x for x in v if x is not None]
        if v and c != z:
            gaps.append(f"{name}: {(st.mean(v) - z) / (c - z) * 100:+.0f}%")
    if z >= c:
        lines += ["", f"Zero-cal ({z * (100 if pct else 1):.3g}) is already at or above calibrated ({c * (100 if pct else 1):.3g}) here, so there is no gap to close."]
    else:
        lines += ["", f"Share of the zero-cal -> calibrated gap closed without labels at n = {last}: " + ", ".join(gaps)]
    return "\n".join(lines)


def per_subject_als(rows):
    keys = [("none", "zero-cal"), ("ea_adabn", "+EA+AdaBN"), ("adabn_im", "+AdaBN+InfoMax")]
    last = list(rows[0]["records"][0]["curves"].keys())[-1]
    lines = [f"AUC on the test half; adaptation used the first half (n = {last}) without labels.", "",
             "| Patient | " + " | ".join(k[1] for k in keys) + " | calibrated |", "|---" * (len(keys) + 2) + "|"]
    for r in rows:
        cells = [subj_mean(r, lambda rec: rec["curves"][last].get(k, {}).get("auc")) for k, _ in keys]
        cal = subj_mean(r, lambda rec: rec["calibrated"]["auc"])
        lines.append(f"| S{r['subject']} | " + " | ".join(f"{v:.3f}" for v in cells) + f" | {cal:.3f} |")
    return "\n".join(lines)


def speller_table(rows):
    models = [("zero_cal", "zero-cal"), ("zero_cal_ea_adabn", "zero-cal+EA+AdaBN"),
              ("zero_cal_adabn_im", "zero-cal+AdaBN+InfoMax"), ("calibrated", "calibrated")]
    sp0 = rows[0]["records"][0]["speller"]["zero_cal"]
    t = rows[0]["timing"]
    out = [f"Timing from the recordings: flash every {t['soa_s']:.2f} s, {t['pause_s']:.1f} s between selections "
           f"(the dataset's own pause). Test = the {sp0['n_chars']} characters fully inside each patient's held-out second half. "
           "Yes/no = attended row (or column) vs each other row (column) of the same character, summing k flashes each; "
           "6x6 = argmax row x argmax column. ITR = Wolpaw bits/min.", ""]
    for task, acc_key, bpm_key, s_key, chance in (("Yes/no (2 choices)", "yesno_acc", "yesno_bpm", "yesno_s_per_sel", 50),
                                                  ("6x6 speller (36 choices)", "char_acc", "char_bpm", "char_s_per_sel", 100 / 36)):
        out += [f"**{task}**, accuracy % (chance {chance:.1f}%) / bits per min, mean over 8 patients", "",
                "| k flashes per option | s per selection | " + " | ".join(m[1] for m in models) + " |",
                "|---" * (len(models) + 2) + "|"]
        for i, k in enumerate(sp0["k"]):
            cells = []
            for key, _ in models:
                a = [subj_mean(r, lambda rec: rec["speller"][key][acc_key][i]) for r in rows]
                b = [subj_mean(r, lambda rec: rec["speller"][key][bpm_key][i]) for r in rows]
                cells.append(f"{st.mean(a) * 100:.1f} / {st.mean(b):.2f}")
            out.append(f"| {k} | {sp0[s_key][i]:.1f} | " + " | ".join(cells) + " |")
        best = []
        for key, name in models:
            b = [max(subj_mean(r, lambda rec, i=i: rec["speller"][key][bpm_key][i]) for i in range(len(sp0["k"]))) for r in rows]
            best.append(f"{name} {st.mean(b):.2f}")
        out += ["", "Best k per patient, mean bits/min: " + ", ".join(best), ""]
    return "\n".join(out)


def export_table(rows):
    exp1 = {r["subject"]: r["records"][0] for r in load(os.path.join(R1, "p300_BNCI2014_008.json")) if "records" in r}
    lines = ["| Patient | exp1 zero-cal AUC (moabb, offline) | zero-cal AUC, causal pipeline P (3 seeds) | ONNX fp32 vs PyTorch max diff | ONNX fp32 AUC (seed 0) | ONNX int8 QDQ AUC | demo segment: events (targets) | demo AUC | demo pipeline vs training max diff |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s = r["subject"]
        e1 = st.mean(x["eegnet_loso"]["auc"] for x in exp1[s]["seeds"]) if s in exp1 else None
        p = subj_mean(r, lambda rec: rec["curves"]["0"]["none"]["auc"])
        ex = r.get("export") or {}
        if "onnx_fp32" not in ex:
            lines.append(f"| S{s} | {e1} | {p:.3f} | export error: {ex.get('error', 'missing')[:120]} | | | | | |")
            continue
        q = ex.get("onnx_int8") or {}
        dc = ex["demo_check"]
        lines.append(f"| S{s} | {e1:.3f} | {p:.3f} | {ex['onnx_fp32']['max_abs_diff_vs_torch']:.1e} | {ex['onnx_fp32']['auc_test_half']:.3f} | "
                     f"{q.get('auc_test_half', float('nan')):.3f} | {dc['n_events']} ({dc['n_target']}) | {dc['auc_demo_pipeline']:.3f} | "
                     f"{dc['max_abs_diff_demo_vs_training_pipeline']:.1e} |")
    c = (rows[0].get("export") or {}).get("cost")
    if c:
        lines += ["", f"Model cost (from the graph, batch 1, per flash): {c['macs']:,} MACs, {c['params']:,} parameters "
                  f"({c['weights_kb_int8']} KB int8 / {c['weights_kb_fp32']} KB fp32 weights), peak activations "
                  f"{c['peak_activation_kb_int8']} KB int8 / {c['peak_activation_kb_fp32']} KB fp32. "
                  f"Estimated {c['est_ms_per_flash_cortex_m4_64mhz'][0]}-{c['est_ms_per_flash_cortex_m4_64mhz'][1]} ms per flash "
                  f"on a Cortex-M4/M33 at 64 MHz ({c['assumption']}); a flash arrives every 250 ms.",
                  f"ONNX sizes: fp32 {rows[0]['export']['onnx_fp32']['kb']} KB, int8 QDQ "
                  f"{(rows[0]['export'].get('onnx_int8') or {}).get('kb')} KB (QDQ adds quantize/dequantize nodes, so the file is not smaller for a model this tiny)."]
    return "\n".join(lines)


def runtime():
    tot, out = 0.0, []
    for f in sorted(os.listdir(R2)):
        if f.endswith(".json") and not f.startswith("prep"):
            w = [r.get("wall_s", 0) for r in load(os.path.join(R2, f))]
            tot += sum(w)
            out.append(f"{f[:-5]}: {len(w)} jobs, {sum(w) / 3600:.2f} GPU-h")
    return "\n".join(out) + f"\nTOTAL exp2 GPU container time: {tot / 3600:.2f} h"


if __name__ == "__main__":
    als = load(os.path.join(R2, "als.json"))
    mi2 = load(os.path.join(R2, "adapt_mi2_eog.json"))
    mi4 = load(os.path.join(R2, "adapt_mi4_eog.json"))
    parts = []
    if als:
        parts += ["## E4a Label-free adaptation, ALS P300 (8 patients, single-flash AUC)",
                  "Stream = the patient's first half (unlabelled, chronological); score = second half, never adapted on. Mean ± sd over patients of the 3-seed mean.", "",
                  curve_table(als, "auc", False, 0.25, "minutes of use"), "", per_subject_als(als),
                  "## E5 Yes/no and 6x6 speller on the 8 ALS patients", speller_table(als),
                  "## E7 Causal online pipeline, ONNX export and browser-demo check", export_table(als)]
    if mi2:
        parts += ["## E4b Label-free adaptation, motor imagery 2-class, EOG regressed out (9 subjects, accuracy %)",
                  "Stream = session T (unlabelled, chronological); score = session E. Chance 50%.", "",
                  curve_table(mi2, "acc", True, 7.5, "minutes (~7.5 s per trial)")]
    if mi4:
        parts += ["## E4c Label-free adaptation, motor imagery 4-class, EOG regressed out (9 subjects, accuracy %)",
                  "Stream = session T (unlabelled, chronological); score = session E. Chance 25%.", "",
                  curve_table(mi4, "acc", True, 7.5, "minutes (~7.5 s per trial)")]
    parts += ["## Runtime", runtime()]
    text = "\n\n".join(parts) + "\n"
    open(os.path.join(R2, "tables2.md"), "w", encoding="utf-8").write(text)
    print(text)
