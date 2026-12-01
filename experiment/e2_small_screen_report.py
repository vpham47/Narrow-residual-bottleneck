#!/usr/bin/env python3
"""This project -- E2 small-checkpoint screen: per-checkpoint descriptive report (NOT a
pairwise/FE fit -- see e2_crossing_analysis.py for that). For each requested model_key,
reports clean accuracy, admission rate, cut-found rate, mean cut size, and null rates,
pooled across every `<tag>_<model_key>_pack_*_cases.csv` cell that exists on disk for it.

Usage:
  python3 e2_small_screen_report.py --workspace . \\
      --model-keys qwen_instruct_0_5b pythia_410m pythia_1b llama32_it_1b
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from typing import List, Optional, Tuple

import pandas as pd


def load_model_key_raw(out_dir: str, model_key: str) -> Tuple[Optional[pd.DataFrame], List[str]]:
    frames = []
    tags_used = []
    for pack in ("pack_a", "pack_b"):
        for fp in sorted(glob.glob(os.path.join(out_dir, f"*_{model_key}_{pack}_cases.csv"))):
            suffix = f"_{model_key}_{pack}_cases.csv"
            tag = os.path.basename(fp)[: -len(suffix)]
            d = pd.read_csv(fp)
            d["pack"] = pack
            d["tag"] = tag
            tags_used.append(tag)
            frames.append(d)
    if not frames:
        return None, []
    return pd.concat(frames, ignore_index=True), sorted(set(tags_used))


def summarize(df: pd.DataFrame) -> dict:
    valid = df[df["valid_case"] == True]
    found = valid[valid["cut_found"] == True]
    n = len(df)
    n_valid = len(valid)
    n_found = len(found)
    return {
        "n_attempted": int(n),
        "n_admissible": int(n_valid),
        "admission_rate": round(n_valid / n, 4) if n else math.nan,
        "clean_accuracy": round(float(df["clean_correct"].mean()), 4) if n else math.nan,
        "cut_found_rate": round(float(valid["cut_found"].mean()), 4) if n_valid else math.nan,
        "mean_cut_size": round(float(found["pos_min_cut_size"].mean()), 4) if n_found else math.nan,
        "n_found": int(n_found),
        "null_relevant_qualify_rate_mean": round(float(found["null_relevant_qualify_rate"].mean()), 4) if n_found else math.nan,
        "null_qualify_rate_mean": round(float(found["null_qualify_rate"].mean()), 4) if n_found else math.nan,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=".")
    ap.add_argument("--model-keys", nargs="+", required=True)
    args = ap.parse_args()

    ws = os.path.abspath(args.workspace)
    out_dir = os.path.join(ws, "custom_outputs")

    report = {}
    for mk in args.model_keys:
        df, tags = load_model_key_raw(out_dir, mk)
        if df is None:
            report[mk] = {"note": "no cell files found"}
            print(f"[e2_small_screen] {mk}: NO cell files found")
            continue
        s = summarize(df)
        s["tags_used"] = tags
        report[mk] = s
        print(f"[e2_small_screen] {mk} (tags={tags}): {json.dumps(s)}")

    out_json = os.path.join(out_dir, "e2_small_screen_report.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {out_json}")

    lines = ["# E2 small-checkpoint screen\n\n",
             "| model_key | n_attempted | n_admissible | admission_rate | clean_accuracy | cut_found_rate | mean_cut_size | n_found | null_relevant_qualify_rate | null_qualify_rate | tags_used |\n",
             "|---|---|---|---|---|---|---|---|---|---|---|\n"]
    for mk, s in report.items():
        if "note" in s:
            lines.append(f"| {mk} | {s['note']} | | | | | | | | | |\n")
            continue
        lines.append(f"| {mk} | {s['n_attempted']} | {s['n_admissible']} | {s['admission_rate']} | "
                      f"{s['clean_accuracy']} | {s['cut_found_rate']} | {s['mean_cut_size']} | {s['n_found']} | "
                      f"{s['null_relevant_qualify_rate_mean']} | {s['null_qualify_rate_mean']} | {s['tags_used']} |\n")
    md = "".join(lines)
    out_md = os.path.join(out_dir, "e2_small_screen_report.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"wrote {out_md}  <-- paste this one to an AI agent / chat")
    print(md)


if __name__ == "__main__":
    main()
