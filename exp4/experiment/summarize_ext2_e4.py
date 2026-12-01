"""Consolidate E4 head-level dissociation cells into a three-row table
(head-cut found fraction / top-importance-head dual-qualify rate / random-head null),
per model x pack, plus a per-model pooled block. Also folds in the validated Qwen2.5-7B
reproduction cells (ext2repro_*) so the extended table shows the original single-model
result alongside the new families.

Emits: custom_outputs/ext2e4_consolidated.json and a markdown table to stdout.
"""
from __future__ import annotations

import glob
import json
import math
from pathlib import Path

import pandas as pd

WS = Path(__file__).resolve().parent
OUT = WS / "custom_outputs"


def load_summaries(tag: str):
    rows = []
    for f in sorted(glob.glob(str(OUT / f"{tag}_*_summary.json"))):
        d = json.load(open(f))
        d["_file"] = Path(f).name
        rows.append(d)
    return rows


def pooled_from_cases(tag: str, model_key: str):
    """Recompute pooled (across packs) rates from per-case CSVs for a model."""
    frames = []
    for f in glob.glob(str(OUT / f"{tag}_{model_key}_*_cases.csv")):
        frames.append(pd.read_csv(f))
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    valid = df[df["valid_case"] == True]
    found = valid[valid["head_cut_found"] == True]
    if len(valid) == 0:
        return None
    return {
        "n_valid": int(len(valid)),
        "n_found": int(len(found)),
        "head_cut_found_rate": float(valid["head_cut_found"].mean()),
        "mean_head_cut_size": float(found["head_cut_size"].mean()) if len(found) else math.nan,
        "keyhead_topk_qualify_rate": float(found["keyhead_topk_qualify"].mean()) if len(found) else math.nan,
        "random_head_null_rate": float(found["random_head_null"].mean()) if len(found) else math.nan,
        "clean_accuracy": float(df["clean_correct"].mean()),
    }


def fmt(x, nd=2):
    if x is None:
        return "n/a"
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return str(x)
    if math.isnan(xf):
        return "n/a"
    return f"{xf:.{nd}f}"


def main():
    # New-family cells (E4) + validated Qwen2.5-7B reproduction cells.
    e4 = load_summaries("ext2e4")
    repro = load_summaries("ext2repro")

    print("## E4 — head-level dissociation, per model x pack\n")
    print("| model | family | scale | pack | clean_acc | n_valid | head-cut found | mean k | "
          "top-imp-head qualifies | random-head null |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    consolidated = {"cells": [], "pooled": {}}
    for d in repro + e4:
        scale_str = str(d.get('parameter_scale', '?')).rstrip('B')
        print(f"| {d['model_key']} | {d.get('model_family','?')} | {scale_str}B "
              f"| {d['pack']} | {fmt(d.get('clean_accuracy'))} | {d['n_valid']} "
              f"| {fmt(d['head_cut_found_rate'])} | {fmt(d.get('mean_head_cut_size'))} "
              f"| {fmt(d['keyhead_topk_qualify_rate'])} | {fmt(d['random_head_null_rate'],3)} |")
        consolidated["cells"].append(d)

    print("\n## E4 — pooled per model (across packs)\n")
    print("| model | family | scale | n_valid | head-cut **found** | top-imp-head **qualifies** | random-head **null** |")
    print("|---|---|---|---|---|---|---|")
    models = [("qwen_instruct_7b", "ext2repro"), ("gemma2_it_9b", "ext2e4"),
              ("qwen3_8b", "ext2e4"), ("llama32_it_3b", "ext2e4")]
    for mk, tag in models:
        p = pooled_from_cases(tag, mk)
        if p is None:
            continue
        # family/scale from any matching summary
        meta = next((d for d in (repro + e4) if d["model_key"] == mk), {})
        fam = meta.get("model_family", "?")
        scale = meta.get("parameter_scale")
        consolidated["pooled"][mk] = {**p, "model_family": fam, "parameter_scale": scale}
        scale_str = str(scale).rstrip('B')
        print(f"| {mk} | {fam} | {scale_str}B | {p['n_valid']} "
              f"| {fmt(p['head_cut_found_rate'])} | {fmt(p['keyhead_topk_qualify_rate'])} "
              f"| {fmt(p['random_head_null_rate'],3)} |")

    (OUT / "ext2e4_consolidated.json").write_text(
        json.dumps(consolidated, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ok] wrote {OUT / 'ext2e4_consolidated.json'}")


if __name__ == "__main__":
    main()
