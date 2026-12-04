"""
Build the "modern" section of app/assets/results.json from saved scores:
the 2025 test set (head vs Community Forensics as published), a common subset
scored by every model (CLIP is slow on CPU, so it was scored on a subset), per
generator results and leave-one-generator-out recall.

    python scripts/final_modern_eval.py --feats feats.npz --report docs/modern_head_report.json \
        --clip outputs/modern_clip.csv --cf outputs/modern_cf.csv --head src/assets/modern_head.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

GEN_NAMES = {"Firefly": "Adobe Firefly", "bytedance_seedream_v4.5_text-to-image": "Seedream 4.5",
             "fast-sdxl": "SDXL", "flux-2": "Flux 2", "flux-2-max": "Flux 2 Max", "flux-2-pro": "Flux 2 Pro",
             "flux-pro_v1.1": "Flux Pro 1.1", "flux_dev": "Flux Dev", "gemini-25-flash-image": "Gemini 2.5 Flash",
             "gemini-3-pro-image-preview": "Gemini 3 Pro", "gpt-image-1.5": "GPT Image 1.5",
             "gpt-image-1_text-to-image": "GPT Image 1", "hidream-i1-dev": "HiDream I1",
             "ideogram_v3": "Ideogram 3", "imagen4_preview": "Imagen 4", "midjourneyv7": "Midjourney v7",
             "reve_text-to-image": "Reve", "stable-diffusion-v35-medium": "SD 3.5 Medium",
             "z-image_turbo": "Z-Image Turbo"}


def acc(y, p):
    pred = (p >= .5).astype(int)
    return {"n": int(len(y)), "accuracy": round(float((pred == y).mean()), 4),
            "ai_caught": round(float(pred[y == 1].mean()), 4) if (y == 1).any() else None,
            "real_correct": round(float(1 - pred[y == 0].mean()), 4) if (y == 0).any() else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--cf", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--results", default="app/assets/results.json")
    a = ap.parse_args()

    rep = json.loads(Path(a.report).read_text())
    head = json.loads(Path(a.head).read_text())
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_modern_head import split_of

    z = np.load(a.feats)
    meta = pd.read_csv(a.feats.replace(".npz", ".csv"))
    web_eval = set(pd.read_csv("/home/claude/modern/webreal_sub/manifest.csv").file)
    meta["part"] = [split_of(r, web_eval) for r in meta.itertuples()]
    X = np.hstack([z["feats"], z["logits"][:, None]])
    h = (X - np.array(head["mean"])) / np.array(head["scale"])
    for i, layer in enumerate(head["layers"]):
        h = h @ np.array(layer["weight"]).T + np.array(layer["bias"])
        if i < len(head["layers"]) - 1:
            h = np.maximum(h, 0)
    meta["modern"] = 1 / (1 + np.exp(-h[:, 0]))
    meta["commfor"] = 1 / (1 + np.exp(-z["logits"]))
    test_files = set(meta.file[meta.part == "test"]) if "part" in meta else None

    clip = pd.read_csv(a.clip)
    cf = pd.read_csv(a.cf)
    common = clip[clip.status == "ok"][["file", "label", "clip_vitl14"]].merge(
        cf[["file", "efficientnet_b0"]], on="file").merge(meta[["file", "modern", "commfor"]], on="file")
    if test_files is not None:
        common = common[common.file.isin(test_files)]
    y = common.label.values
    subset = {"n": int(len(common)), "models": [
        {"name": "Real or AI? 2025 detector", **acc(y, common.modern.values)},
        {"name": "Community Forensics (as published)", **acc(y, common.commfor.values)},
        {"name": "CLIP ViT-L/14 (our GenImage model)", **acc(y, common.clip_vitl14.values)},
        {"name": "EfficientNet-B0 (our GenImage model)", **acc(y, common.efficientnet_b0.values)}]}

    per_gen = [{"generator": GEN_NAMES.get(g, g), "Real or AI? 2025 detector": v["modern_head"],
                "Community Forensics": v["original"]} for g, v in rep["per_generator_test"].items()]
    logo = [{"generator": GEN_NAMES.get(g, g), "recall": v} for g, v in rep["leave_one_generator_out_recall"].items()]
    m, o = rep["modern_head"], rep["community_forensics_original"]
    out = {
        "test_n": rep["test_n"], "train_n": rep["train_n"],
        "head": {k: m[k] for k in m}, "commfor": {k: o[k] for k in o},
        "common_subset": subset, "per_generator": per_gen, "logo": logo,
        "logo_mean": rep["leave_one_generator_out_mean"],
    }
    res = json.loads(Path(a.results).read_text())
    res["modern"] = out
    Path(a.results).write_text(json.dumps(res, indent=1))
    print(json.dumps(subset, indent=1))
    print("head all test:", m["all test"])


if __name__ == "__main__":
    main()
