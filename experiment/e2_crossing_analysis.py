#!/usr/bin/env python3
"""This project -- E2 crossing-slope check, generalized to ANY pair of model_keys (any two
checkpoints with distinct scale_num, same or different family): does the within-prompt
narrowing slope between two scales survive on a large, non-selected pool, and is it a
selection artifact of which prompts happen to be admissible at both?

Originally written for 1.5B/3B (where the historical baseline is beta=-0.906 on 32 matched
pairs from ranks 1-120); that specific pair still gets a pass/fail reproduction check
against those historical numbers. Any OTHER pair (e.g. --model-key-lo qwen_instruct_0_5b
--model-key-hi qwen_instruct_1_5b, or pythia_410m/pythia_1b) just reports the current-pool
fit directly -- there's no prior result to gate against, this IS the discovery run.

Reads whatever `<tag>_<model_key>_pack_*_cases.csv` cell files exist in custom_outputs/ for
the two requested model_keys (auto-discovered by filename via glob, restricted to
ALLOWED_TAG_RE so unrelated experiments sharing the same filename shape -- layerband,
phase1g1, hardnull, etc. -- don't get silently pooled in).

Output filenames are suffixed with the model-key pair (e.g.
`e2_crossing_growth_report_pythia_410m_vs_pythia_1b.json/.md`) so different pairs don't
clobber each other; a copy is ALSO written to the unsuffixed
`e2_crossing_growth_report.json/.md` as a "most-recently-run" convenience alias.

Usage:
  python3 e2_crossing_analysis.py --workspace .                                     # 1.5B vs 3B (default)
  python3 e2_crossing_analysis.py --workspace . --model-key-lo qwen_instruct_0_5b --model-key-hi qwen_instruct_1_5b --target 0
  python3 e2_crossing_analysis.py --workspace . --model-key-lo pythia_410m --model-key-hi pythia_1b --target 0
  python3 e2_crossing_analysis.py --workspace . --model-key-lo qwen_instruct_0_5b --model-key-hi qwen_instruct_1_5b --count-only
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
from typing import List, Tuple

import pandas as pd

import e2_crossing_lib as lib

HISTORICAL_PAIR = ("qwen_instruct_1_5b", "qwen_instruct_3b")
HISTORICAL_TARGETS = {"beta": -0.906, "p": 0.034, "narrow": 14, "widen": 6, "tied": 12}

# IMPORTANT: only tags belonging to this matched-rank pool (the original ranks-1-120
# phase2/phase2ext/phase3 cells, plus "cross<N>"/"smallscreen<N>" growth batches). Any
# custom_outputs/*_<model_key>_pack_*_cases.csv from an UNRELATED experiment (layerband
# layer sweeps, phase1g1 pilot, hardnull reruns, q3ladder, etc.) shares this exact filename
# shape and must NOT be silently pooled in -- an earlier version of this script did that by
# accident (produced NaN slopes because the schemas don't line up on concat). Extend this,
# not the glob pattern, if a new legitimate tag scheme is introduced.
ALLOWED_TAG_RE = re.compile(r"^(phase2|phase2ext|phase3|cross\d+|smallscreen\d*)$")


def discover_cells(out_dir: str, model_key: str) -> List[Tuple[str, str, str]]:
    cells = []
    skipped = []
    for pack in ("pack_a", "pack_b"):
        pattern = os.path.join(out_dir, f"*_{model_key}_{pack}_cases.csv")
        for fp in sorted(glob.glob(pattern)):
            fname = os.path.basename(fp)
            suffix = f"_{model_key}_{pack}_cases.csv"
            tag = fname[: -len(suffix)]
            if not ALLOWED_TAG_RE.match(tag):
                skipped.append(fname)
                continue
            cells.append((tag, model_key, pack))
    if skipped:
        print(f"[e2_crossing] skipped {len(skipped)} file(s) for {model_key} with tags outside "
              f"this matched-rank pool (different experiment/config, not pooled): {skipped}")
    return cells


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=".")
    ap.add_argument("--model-key-lo", default="qwen_instruct_1_5b")
    ap.add_argument("--model-key-hi", default="qwen_instruct_3b")
    ap.add_argument("--target", type=int, default=None,
                     help="matched-pair target; default 150 for the historical 1.5B/3B pair, 100 otherwise")
    ap.add_argument("--count-only", action="store_true",
                     help="print current matched-pair count for the pair and exit 0")
    args = ap.parse_args()

    mk_lo, mk_hi = args.model_key_lo, args.model_key_hi
    if mk_lo not in lib.MODEL_KEY_SCALE or mk_hi not in lib.MODEL_KEY_SCALE:
        unknown = [mk for mk in (mk_lo, mk_hi) if mk not in lib.MODEL_KEY_SCALE]
        print(f"[e2_crossing] ERROR: unknown model_key(s) {unknown} -- add to "
              f"e2_crossing_lib.MODEL_KEY_SCALE (mirroring custom_experiment.MODEL_SPECS) first.")
        sys.exit(2)
    scale_lo, scale_hi = lib.MODEL_KEY_SCALE[mk_lo], lib.MODEL_KEY_SCALE[mk_hi]
    if scale_lo == scale_hi:
        print(f"[e2_crossing] ERROR: {mk_lo} and {mk_hi} have the SAME scale_num ({scale_lo}) -- "
              f"the within-prompt FE groups rows by scale, so two different checkpoints with an "
              f"identical scale_num would be silently merged into one indistinguishable group. "
              f"Refusing to run; this needs a model_key-aware (not scale-aware) FE if that's really wanted.")
        sys.exit(2)
    scales = sorted([scale_lo, scale_hi])
    is_historical = (mk_lo, mk_hi) == HISTORICAL_PAIR or (mk_hi, mk_lo) == HISTORICAL_PAIR
    target = args.target if args.target is not None else (150 if is_historical else 100)
    pair_label = f"{mk_lo}_vs_{mk_hi}"

    ws = os.path.abspath(args.workspace)
    out_dir = os.path.join(ws, "custom_outputs")

    pair_cells = discover_cells(out_dir, mk_lo) + discover_cells(out_dir, mk_hi)
    raw_pool, missing_files = lib.load_raw(out_dir, pair_cells)
    vf_pool = lib.valid_found(raw_pool)

    if args.count_only:
        n = lib.count_matched_pairs(raw_pool, scales)
        print(n)
        sys.exit(0)

    print(f"[e2_crossing] pair=({mk_lo}, {mk_hi}) scales={scales} discovered {len(pair_cells)} cell files "
          f"(tags: {sorted(set(c[0] for c in pair_cells))})")
    if missing_files:
        print(f"[e2_crossing] NOTE no files found for: {missing_files}")

    report = {"model_key_pair": [mk_lo, mk_hi], "scale_pair": scales, "target": target,
              "cells_used": pair_cells, "missing_files": missing_files}

    # ---- baseline fit: original ranks-1-120 cells only (phase2/phase2ext/phase3) ----
    baseline_cells = [c for c in pair_cells if c[0] in ("phase2", "phase2ext", "phase3")]
    raw_baseline, _ = lib.load_raw(out_dir, baseline_cells)
    vf_baseline = lib.valid_found(raw_baseline)
    baseline_fe = lib.within_prompt_fe(vf_baseline, scales)
    report["baseline_fit_ranks_1_120"] = {"fe": baseline_fe}
    print(f"\n=== BASELINE FIT (ranks 1-120, {mk_lo} vs {mk_hi}) ===")
    print(json.dumps(baseline_fe, indent=2))

    if is_historical:
        sr = baseline_fe.get("matched_pair_sign_rate", {})
        gate_checks = {
            "beta_close_to_-0.906": abs(baseline_fe.get("beta_per_doubling", 999) - HISTORICAL_TARGETS["beta"]) < 0.02,
            "p_close_to_0.034": abs(baseline_fe.get("p_value", 999) - HISTORICAL_TARGETS["p"]) < 0.01,
            "narrow_14": sr.get("narrowing_pairs") == HISTORICAL_TARGETS["narrow"],
            "widen_6": sr.get("widening_pairs") == HISTORICAL_TARGETS["widen"],
            "tied_12": sr.get("tied_pairs") == HISTORICAL_TARGETS["tied"],
        }
        gate_passed = all(gate_checks.values())
        report["historical_sanity_gate"] = {"checks": gate_checks, "passed": gate_passed}
        print("historical 1.5B/3B sanity-gate checks:", gate_checks)
        if not gate_passed:
            print("\n!!! HISTORICAL SANITY GATE FAILED -- stopping before current-pool analysis !!!")
            _write(ws, report, pair_label)
            sys.exit(1)
        print("Historical gate PASSED.")
    else:
        print(f"(no historical baseline for pair ({mk_lo}, {mk_hi}) -- this is a discovery run, no gate to check)")

    # ---- current-pool fit: ALL discovered cells for this pair (baseline + any growth batches) ----
    matched_count = lib.count_matched_pairs(raw_pool, scales)
    current_fe = lib.within_prompt_fe(vf_pool, scales)
    report["current_pool"] = {
        "matched_pairs_achieved": matched_count,
        "target": target,
        "target_met": matched_count >= target,
        "fe": current_fe,
    }
    print(f"\n=== CURRENT POOL -- matched pairs = {matched_count} "
          f"(target >={target}: {'MET' if matched_count >= target else 'NOT MET'}) ===")
    print(json.dumps(current_fe, indent=2))

    # ---- selection check ----
    per_scale_reg = lib.per_scale_simple_regression(vf_pool, scales, lib.COVARIATE_COL)
    controlled_fe = lib.within_prompt_fe(vf_pool, scales, covariate_col=lib.COVARIATE_COL)
    report["selection_check"] = {
        "covariate_used": lib.COVARIATE_COL,
        "cut_size_vs_covariate_per_scale": per_scale_reg,
        "crossing_slope_difficulty_controlled": controlled_fe,
    }
    print(f"\n=== selection check (cut_size ~ {lib.COVARIATE_COL} per scale) ===")
    print(json.dumps(per_scale_reg, indent=2))
    print("\ndifficulty-controlled crossing slope:")
    print(json.dumps(controlled_fe, indent=2))

    # per-scale admission (incl. clean accuracy) + cell null stats, on the current pool's raw rows
    admission_stats = lib.per_scale_admission_stats(raw_pool, scales, lib.COVARIATE_COL)
    cell_null_stats = lib.per_cell_null_stats(raw_pool, scales)
    report["per_scale_admission_stats"] = admission_stats
    report["per_cell_null_stats"] = cell_null_stats
    print("\n=== per-scale admission stats (incl. clean accuracy) ===")
    print(json.dumps(admission_stats, indent=2))
    print("\n=== per-cell (scale/pack) cut-found / cut-size / null stats ===")
    print(json.dumps(cell_null_stats, indent=2))

    # ---- bonus, unrelated to the requested pair: balanced panel across the Qwen 4-scale ladder ----
    raw_full, missing_full = lib.load_raw(out_dir, lib.BASE_CELLS)
    vf_full = lib.valid_found(raw_full)
    balanced_fe = lib.within_prompt_fe(vf_full, lib.BASE_CELLS_SCALES, require_all=True)
    report["bonus_balanced_panel_qwen_4_scale"] = {"fe": balanced_fe, "missing_files": missing_full}
    print("\n=== BONUS: balanced panel, admissible at ALL 4 Qwen scales (existing data, unrelated to requested pair) ===")
    print(json.dumps(balanced_fe, indent=2))

    _write(ws, report, pair_label)


def _write(ws: str, report: dict, pair_label: str) -> None:
    md = _build_markdown(report, pair_label)
    for suffix in (f"_{pair_label}", ""):  # suffixed = permanent record, unsuffixed = latest-run alias
        json_path = os.path.join(ws, "custom_outputs", f"e2_crossing_growth_report{suffix}.json")
        md_path = os.path.join(ws, "custom_outputs", f"e2_crossing_growth_report{suffix}.md")
        with open(json_path, "w") as f:
            json.dump(report, f, indent=2)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md)
        print(f"wrote {json_path}")
        print(f"wrote {md_path}" + ("  <-- paste this one to an AI agent / chat" if suffix else "  (latest-run alias)"))
    print(md)


def _fe_row(label: str, fe: dict) -> str:
    if "beta_per_doubling" not in fe:
        return f"| {label} | {fe.get('note', 'n/a')} | | | | | | | | |"
    sr = fe.get("matched_pair_sign_rate", {})
    return (f"| {label} | {fe['beta_per_doubling']} | {fe['cluster_robust_se']} | {fe['t']} | "
            f"{fe['p_value']} | {fe['n_obs']} | {fe['n_matched_prompts']} | "
            f"{sr.get('narrowing_pairs')} | {sr.get('widening_pairs')} | {sr.get('tied_pairs')} |")


def _build_markdown(report: dict, pair_label: str) -> str:
    L = []
    L.append(f"# E2 crossing-slope report: {pair_label.replace('_vs_', ' vs ')}\n")
    L.append(f"Cell files used: `{report.get('cells_used')}`\n")
    if report.get("missing_files"):
        L.append(f"**No files found for:** {report['missing_files']}\n")

    if "historical_sanity_gate" in report:
        g = report["historical_sanity_gate"]
        L.append(f"\n## Historical sanity gate (1.5B/3B only): {'PASSED' if g['passed'] else 'FAILED'}\n")

    L.append("\n## Matched-pair count\n")
    cp = report.get("current_pool", {})
    L.append(f"- Achieved: **{cp.get('matched_pairs_achieved')}**\n"
             f"- Target (>= {cp.get('target')}) met: **{cp.get('target_met')}**\n")

    L.append("\n## Crossing slope: baseline (ranks 1-120) vs current pool vs difficulty-controlled\n")
    L.append("| fit | beta/doubling | cluster SE | t | p | n_obs | n_clusters | narrow | widen | tied |\n")
    L.append("|---|---|---|---|---|---|---|---|---|---|\n")
    L.append(_fe_row("Baseline (ranks 1-120)", report.get("baseline_fit_ranks_1_120", {}).get("fe", {})) + "\n")
    L.append(_fe_row("Current pool (raw)", cp.get("fe", {})) + "\n")
    L.append(_fe_row(f"Difficulty-controlled ({report.get('selection_check', {}).get('covariate_used')})",
                      report.get("selection_check", {}).get("crossing_slope_difficulty_controlled", {})) + "\n")
    L.append(_fe_row("Bonus: balanced panel (Qwen 4-scale ladder, existing data, unrelated to this pair)",
                      report.get("bonus_balanced_panel_qwen_4_scale", {}).get("fe", {})) + "\n")

    L.append(f"\n## Selection check: cut_size ~ {report.get('selection_check', {}).get('covariate_used')} per scale\n")
    L.append("| scale | beta | se | t | p | n |\n|---|---|---|---|---|---|\n")
    for scale, r in report.get("selection_check", {}).get("cut_size_vs_covariate_per_scale", {}).items():
        if "beta" in r:
            L.append(f"| {scale} | {r['beta']} | {r['se']} | {r['t']} | {r['p']} | {r['n']} |\n")
        else:
            L.append(f"| {scale} | {r.get('note')} | | | | {r.get('n')} |\n")

    L.append("\n## Per-scale attempted / admissible / clean accuracy\n")
    L.append("| scale | n_attempted | n_admissible | admission_rate | clean_accuracy | mean_Delta(x) |\n")
    L.append("|---|---|---|---|---|---|\n")
    for scale, r in report.get("per_scale_admission_stats", {}).items():
        covcol = [k for k in r if k.startswith("mean_")]
        meandx = r.get(covcol[0]) if covcol else None
        L.append(f"| {scale} | {r.get('n_attempted')} | {r.get('n_admissible')} | {r.get('admission_rate')} | "
                 f"{r.get('clean_accuracy')} | {meandx} |\n")

    L.append("\n## Per-cell (scale/pack): cut-found rate, mean cut size, null rates\n")
    L.append("| scale/pack | n_valid | cut_found_rate | mean_cut_size | n_found (backs null rates below) | null_relevant_qualify_rate | null_qualify_rate |\n")
    L.append("|---|---|---|---|---|---|---|\n")
    for cell, r in report.get("per_cell_null_stats", {}).items():
        L.append(f"| {cell} | {r.get('n_valid')} | {r.get('cut_found_rate')} | {r.get('mean_cut_size')} | "
                 f"{r.get('n_found')} | {r.get('null_relevant_qualify_rate_mean')} | {r.get('null_qualify_rate_mean')} |\n")

    return "".join(L)


if __name__ == "__main__":
    main()
