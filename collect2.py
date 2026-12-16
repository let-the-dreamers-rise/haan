"""Assemble exp2 results fetched from the Modal volume (stdlib only).

    modal volume get mozilla-exp1-cache results2 results2_raw
    python collect2.py [results2_raw/results2] [results2] [demo/assets]

Writes results2/<part>.json (blobs stripped) and demo/assets/ + demo/assets.zip.
"""
import base64
import glob
import json
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results2_raw")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results2")
DEMO = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "demo", "assets")


def write_demo(rows, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    manifest = {"what": "Zero-calibration P300 yes/no decoder: one model per ALS patient, trained only on the other 7 patients",
                "pipeline": "raw uV @256 Hz -> causal Butterworth band-pass 1-20 Hz, order 4, SOS, zero initial state -> "
                            "for each flash onset t take samples [t, t+205), every 2nd -> x0.01 -> model",
                "input": {"name": "x", "shape": [1, 8, 103], "dtype": "float32"},
                "output": {"name": "logit", "shape": [1, 1],
                           "meaning": "target logit minus non-target logit; higher = this flash was attended"},
                "patients": []}
    for r in sorted(rows, key=lambda r: r["subject"]):
        ex = r.get("export") or {}
        s = r["subject"]
        if "onnx_fp32_b64" not in ex or "demo_bin_b64" not in ex:
            manifest["patients"].append({"subject": s, "error": ex.get("error", "missing")})
            continue
        files = {"model": f"p300_S{s}.onnx", "raw": f"raw_S{s}.bin", "meta": f"raw_S{s}.json"}
        open(os.path.join(out_dir, files["model"]), "wb").write(base64.b64decode(ex["onnx_fp32_b64"]))
        open(os.path.join(out_dir, files["raw"]), "wb").write(base64.b64decode(ex["demo_bin_b64"]))
        json.dump(ex["demo_meta"], open(os.path.join(out_dir, files["meta"]), "w"), indent=1)
        if "onnx_int8_b64" in ex:
            files["model_int8_qdq"] = f"p300_S{s}_int8.onnx"
            open(os.path.join(out_dir, files["model_int8_qdq"]), "wb").write(base64.b64decode(ex["onnx_int8_b64"]))
        manifest["patients"].append({"subject": s, "files": files,
                                     "zero_cal_auc_test_half_seed0": ex["onnx_fp32"]["auc_test_half"],
                                     "onnx_int8": ex.get("onnx_int8"), "segment_check": ex["demo_check"]})
        manifest["attribution"] = ex["demo_meta"]["attribution"]
    json.dump(manifest, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
    zpath = out_dir.rstrip("/\\") + ".zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(out_dir)):
            z.write(os.path.join(out_dir, f), arcname=f"demo_assets/{f}")
    return os.path.getsize(zpath)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    root = RAW if glob.glob(os.path.join(RAW, "*", "S*.json")) else os.path.join(RAW, "results2")
    for part_dir in sorted(glob.glob(os.path.join(root, "*"))):
        part = os.path.basename(part_dir)
        rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(part_dir, "S*.json")))]
        rows.sort(key=lambda r: r["subject"])
        if part == "als":
            print("demo zip bytes:", write_demo(rows, DEMO))
            for r in rows:
                for k in [k for k in (r.get("export") or {}) if k.endswith("_b64")]:
                    r["export"].pop(k)
        json.dump(rows, open(os.path.join(OUT, f"{part}.json"), "w"), indent=1)
        print(part, len(rows), "subjects")
