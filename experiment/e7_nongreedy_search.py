"""This project -- E7: non-greedy search comparison (attack the "upper bound" limitation).

Closes: "your greedy tightness check only covers k<=3, a biased subsample where greedy is
easiest to get right" (experiment_plan.md, Tier 3, E7).

Reuses phase2_finer_cut.py's exact primitives (build_finer_bundle, joint_scores_for_positions,
qualifies, greedy_min_cut) -- same pattern as hardnull_greedyval.py -- and adds two
new diagnostics on top, both on the synthetic controlled benchmark (same object the original
greedy-optimality check used):

  1. BEAM SEARCH (the "cheap compromise" per the plan). Greedy forward selection is beam
     search with beam_width=1: at each step it picks the ONE candidate that maximizes
     min(restore,ablate), which can lock in a locally-good-but-globally-suboptimal choice
     early on. Beam search keeps the top `beam_width` partial candidate sets at every size
     level (expanding each into every possible next-position extension, then pruning back
     to `beam_width` by score) before checking qualification -- a strict generalization of
     greedy that searches a much wider slice of the combinatorial space. Reports the
     distribution of (greedy_size - beam_size): 0 means greedy was already as tight as the
     wider search found; positive means beam found something smaller.
  2. EXTENDED EXHAUSTIVE CHECK, k<=5 (was k<=3 in hardnull_greedyval.py). Same
     method (exhaustively test every size-(k-1) subset of the pool; greedy is the true
     minimum iff none of them also qualifies), just with the hardcoded k<=3 gate raised to
     k<=5 -- feasibility is still governed by the existing max_combos budget check, which
     naturally skips cases where the pool is too large for the given k (typical relevant
     pools here are ~15-20 positions, so comb(pool, k-1) stays checkable through k=5 for
     the common case; only unusually large pools get skipped, same as before).

Outputs one CSV per (model, pack) under custom_outputs/e7_* and a summary JSON with the
size-difference distribution and the true-min rate broken out BY k (so k=4 and k=5 get
their own tightness estimate, not just a pooled k<=3 number).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import zlib
from itertools import combinations
from math import comb
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch

import custom_experiment as ce
import phase2_finer_cut as p2


# ----------------------------- beam search -----------------------------

def beam_search_min_cut(*, model, label_token_ids, bundle, layer_label, layer_idx,
                        candidate_positions: List[int], correct_label, clean_prob, scrub_prob,
                        harm, thr: float = 0.8, beam_width: int = 8,
                        max_size: Optional[int] = None) -> Tuple[List[int], float, float]:
    if max_size is None:
        max_size = len(candidate_positions)

    def score_set(positions):
        rs, as_, ra, aa = p2.joint_scores_for_positions(
            model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
            layer_idx=layer_idx, positions=positions, correct_label=correct_label,
            clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm)
        m = min(rs if pd.notna(rs) else -9.0, as_ if pd.notna(as_) else -9.0)
        return rs, as_, ra, aa, m

    beams = []
    for pos in candidate_positions:
        rs, as_, ra, aa, m = score_set([pos])
        beams.append(([pos], m, rs, as_, ra, aa))
    qualified = [b for b in beams if p2.qualifies(b[2], b[3], b[4], b[5], correct_label, thr)]
    if qualified:
        best = max(qualified, key=lambda b: b[1])
        return best[0], float(best[2]), float(best[3])
    beams.sort(key=lambda b: b[1], reverse=True)
    beams = beams[:beam_width]

    size = 1
    while size < max_size:
        size += 1
        new_beams = []
        seen = set()
        for chosen, _score, _rs, _as, _ra, _aa in beams:
            remaining = [p for p in candidate_positions if p not in chosen]
            for pos in remaining:
                trial = chosen + [pos]
                key = frozenset(trial)
                if key in seen:
                    continue
                seen.add(key)
                rs2, as_2, ra2, aa2, m2 = score_set(trial)
                new_beams.append((trial, m2, rs2, as_2, ra2, aa2))
        if not new_beams:
            break
        qualified = [b for b in new_beams if p2.qualifies(b[2], b[3], b[4], b[5], correct_label, thr)]
        if qualified:
            best = max(qualified, key=lambda b: b[1])
            return best[0], float(best[2]), float(best[3])
        new_beams.sort(key=lambda b: b[1], reverse=True)
        beams = new_beams[:beam_width]
    return [], math.nan, math.nan


# ----------------------------- extended exhaustive check -----------------------------

def exhaustive_true_min(*, model, label_token_ids, bundle, layer_label, layer_idx,
                        cut: List[int], pool: List[int], correct_label, clean_prob, scrub_prob,
                        harm, thr: float = 0.8, max_combos: int = 5000,
                        max_k_checked: int = 5) -> Optional[bool]:
    """Generalizes hardnull_greedyval.greedy_is_true_min from k<=3 to k<=max_k_checked."""
    k = len(cut)
    if k == 0 or k > max_k_checked:
        return None
    if k == 1:
        return True
    if comb(len(pool), k - 1) > max_combos:
        return None
    for sub in combinations(pool, k - 1):
        rs, as_, ra, aa = p2.joint_scores_for_positions(
            model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
            layer_idx=layer_idx, positions=list(sub), correct_label=correct_label,
            clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm)
        if p2.qualifies(rs, as_, ra, aa, correct_label, thr):
            return False
    return True


# ----------------------------- per-case driver -----------------------------

def evaluate_case_e7(*, model, label_token_ids, bundle: p2.FinerBundle, layer_label: str,
                     beam_width: int, max_combos: int, max_k_checked: int) -> Dict[str, Any]:
    row = bundle.row
    correct_label = str(row["correct_label"])
    clean_prob = float(bundle.clean_probs[correct_label])
    scrub_prob = float(bundle.scrubbed_probs[correct_label])
    harm = clean_prob - scrub_prob
    valid = bool(bundle.clean_argmax == correct_label and harm >= 0.20)
    layer_idx = ce.resolve_layer_index(bundle.num_layers, layer_label)
    rec: Dict[str, Any] = {
        "prompt_id": str(row["prompt_id"]), "prompt_family": str(row["prompt_family"]),
        "lexical_pack": str(row["lexical_pack"]), "correct_label": correct_label,
        "clean_correct": bool(bundle.clean_argmax == correct_label), "harm": harm,
        "valid_case": valid, "n_relevant_positions": len(bundle.relevant_positions),
    }
    if not valid:
        rec.update({"greedy_cut_found": False, "greedy_size": math.nan,
                   "beam_cut_found": False, "beam_size": math.nan,
                   "size_diff_greedy_minus_beam": math.nan, "greedy_is_true_min_ext": None})
        return rec

    g_cut, g_rs, g_as = p2.greedy_min_cut(
        model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
        layer_idx=layer_idx, candidate_positions=bundle.relevant_positions, correct_label=correct_label,
        clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm)
    b_cut, b_rs, b_as = beam_search_min_cut(
        model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
        layer_idx=layer_idx, candidate_positions=bundle.relevant_positions, correct_label=correct_label,
        clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm, beam_width=beam_width)

    g_found, b_found = len(g_cut) > 0, len(b_cut) > 0
    gk, bk = len(g_cut), len(b_cut)
    rec.update({
        "greedy_cut_found": g_found, "greedy_size": float(gk) if g_found else math.nan,
        "greedy_positions_json": json.dumps(g_cut),
        "beam_cut_found": b_found, "beam_size": float(bk) if b_found else math.nan,
        "beam_positions_json": json.dumps(b_cut),
        "size_diff_greedy_minus_beam": float(gk - bk) if (g_found and b_found) else math.nan,
    })
    if g_found:
        rec["greedy_is_true_min_ext"] = exhaustive_true_min(
            model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
            layer_idx=layer_idx, cut=g_cut, pool=bundle.relevant_positions, correct_label=correct_label,
            clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm, max_combos=max_combos,
            max_k_checked=max_k_checked)
    else:
        rec["greedy_is_true_min_ext"] = None
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--packs", nargs="+", default=["pack_a", "pack_b"])
    ap.add_argument("--max-examples", type=int, default=60)
    ap.add_argument("--layer-label", default="half")
    ap.add_argument("--max-valid-per-cell", type=int, default=40,
                    help="beam search + extended exhaustive check cost much more per case "
                         "than plain greedy, so keep this modest (plan: 'on a subsample').")
    ap.add_argument("--beam-width", type=int, default=8)
    ap.add_argument("--max-combos", type=int, default=5000,
                    help="feasibility budget for the exhaustive check; typical relevant "
                         "pools here are ~15-20 positions, so this comfortably covers "
                         "comb(pool, k-1) through k=5.")
    ap.add_argument("--max-k-checked", type=int, default=5)
    ap.add_argument("--tag", default="e7")
    args = ap.parse_args()

    workspace = Path(args.workspace).resolve()
    rows_all = ce.jsonl_load(workspace / "prompts.jsonl")
    ranks = set(range(1, args.max_examples + 1))
    spec = ce.MODEL_SPECS[args.model_key]
    print(f"[e7] loading {spec['model_id']} ...", flush=True)
    model, tokenizer = ce.load_model_and_tokenizer(str(spec["model_id"]))
    label_token_ids = ce.resolve_single_token_ids(tokenizer, ce.LABELS)
    cell_summaries: Dict[str, Any] = {}
    try:
        for pack in args.packs:
            rows = [r for r in rows_all if int(r["example_rank"]) in ranks and str(r["lexical_pack"]) == pack]
            print(f"[e7] {args.model_key}/{pack}: {len(rows)} prompts", flush=True)
            records: List[Dict[str, Any]] = []
            n_valid = 0
            for i, row in enumerate(rows):
                if n_valid >= args.max_valid_per_cell:
                    break
                bundle = p2.build_finer_bundle(
                    model=model, tokenizer=tokenizer, label_token_ids=label_token_ids,
                    row=row, layer_labels=[args.layer_label])
                rec = evaluate_case_e7(
                    model=model, label_token_ids=label_token_ids, bundle=bundle,
                    layer_label=args.layer_label, beam_width=args.beam_width,
                    max_combos=args.max_combos, max_k_checked=args.max_k_checked)
                if rec["valid_case"]:
                    n_valid += 1
                rec.update({"model_key": args.model_key, "parameter_scale": spec["parameter_scale"],
                           "model_family": spec["model_family"]})
                records.append(rec)
                if (i + 1) % 10 == 0:
                    print(f"    ... {i+1}/{len(rows)} (valid={n_valid})", flush=True)
            df = pd.DataFrame(records)
            df.to_csv(workspace / "custom_outputs" / f"{args.tag}_{args.model_key}_{pack}_cases.csv", index=False)

            both_found = df[(df["greedy_cut_found"] == True) & (df["beam_cut_found"] == True)]
            diffs = both_found["size_diff_greedy_minus_beam"].dropna()
            gtm = df["greedy_is_true_min_ext"].dropna() if "greedy_is_true_min_ext" in df else pd.Series([], dtype=object)
            gtm_by_k: Dict[str, Any] = {}
            for k in range(1, args.max_k_checked + 1):
                sub = df[(df["greedy_cut_found"] == True) & (df["greedy_size"] == k)
                        & df["greedy_is_true_min_ext"].notna()]
                if len(sub):
                    gtm_by_k[str(k)] = {
                        "n_checked": int(len(sub)),
                        "true_min_rate": float(sub["greedy_is_true_min_ext"].mean()),
                    }
            s = {
                "n_cases": int(len(df)),
                "n_valid": int((df["valid_case"] == True).sum()),
                "n_greedy_found": int(df["greedy_cut_found"].sum()),
                "n_beam_found": int(df["beam_cut_found"].sum()),
                "n_both_found": int(len(both_found)),
                "mean_size_diff_greedy_minus_beam": float(diffs.mean()) if len(diffs) else math.nan,
                "size_diff_distribution": diffs.value_counts().sort_index().to_dict() if len(diffs) else {},
                "beam_strictly_smaller_rate": float((diffs > 0).mean()) if len(diffs) else math.nan,
                "greedy_true_min_rate_overall": float(gtm.mean()) if len(gtm) else math.nan,
                "n_true_min_checked_overall": int(len(gtm)),
                "greedy_true_min_rate_by_k": gtm_by_k,
            }
            cell_summaries[pack] = s
            print(f"    [{pack}] {json.dumps(s, default=str)}", flush=True)
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out = workspace / "custom_outputs" / f"{args.tag}_{args.model_key}_summary.json"
    out.write_text(json.dumps(cell_summaries, indent=2, default=str), encoding="utf-8")
    print(f"[e7] wrote {out}")
    for pack, s in cell_summaries.items():
        print(f"  [{args.model_key}/{pack}] beam_strictly_smaller_rate={s['beam_strictly_smaller_rate']} "
              f"mean_size_diff={s['mean_size_diff_greedy_minus_beam']} "
              f"true_min_by_k={s['greedy_true_min_rate_by_k']}")


if __name__ == "__main__":
    main()
