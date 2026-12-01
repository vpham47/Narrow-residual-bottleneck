"""Panel b -- per-case permutation p-values (GPU job, run on the HPC).

Closes the paper's weakest statistical point: the main tables' n_null in
{10,12} resolves a per-case null only to 1/n_null, so no single case can be
significant on its own -- the aggregate "0.012" is doing all the work. This
script runs n_null=200 per located cut (not 1000: BH is step-up, so if the
null is genuinely near-zero, 200 draws already resolves p to 0.005, which is
enough for BH to reject at q=0.05 once a nontrivial fraction of cases hit
zero qualifying draws).

TWO p-value estimators are computed from the SAME 200 null draws per case
(no extra forward passes over an earlier binary-only version -- the raw
per-draw score was always computed to check qualification, it just wasn't
kept):

  1. BINARY (p_value_add1, kept for the appendix): does the null draw
     dual-QUALIFY (restore>=thr AND ablate>=thr AND argmax conditions)? This
     floors almost every case at the same value (1/(n_null+1)) the moment
     zero draws qualify, which is most of them -- correct, but it wastes the
     graded information in HOW FAR the null sits below the located cut.
  2. CONTINUOUS (p_value_continuous, the MAIN-TEXT statistic): rank the
     located cut's own dual_min = min(restore, ablate) = T_i against the
     null draws' T_null[i,j] = min(restore_j, ablate_j), using
         p_i = (#{j : T_null[i,j] >= T_i} + 1) / (n_null + 1)
     (>= so ties count against the located cut -- the conservative
     direction). This is exactly rho_null from Section 3.5, computed
     per-case instead of pooled, and it spreads the CDF off the resolution
     floor instead of piling nearly everything onto one point.

CAPTION DISCIPLINE (do not silently drop any of these):
  - This tests EACH CASE against ITS OWN null ("how rare is a random size-k
    set this causally complete, for this specific prompt"), not "the located
    cut is significant at p<0.05" -- greedy SEARCHED UNTIL IT QUALIFIED, so
    framing this as a significance test of the cut itself is circular. Frame
    it as rarity: p_i is the fraction of random size-k draws that match or
    exceed the located cut's dual score.
  - The null is drawn from bundle.relevant_positions (the RELEVANT-ONLY
    pool, Section 3.5's harder of the two null pools) -- not all_evidence_positions.
    State this explicitly; the two pools give different rates.
  - n_null=200 per case with the add-one estimator means p-values are
    DISCRETE on multiples of 1/201 -- the uniform-diagonal comparison (for
    the ECDF view) is an approximation at that resolution, not exact.
  - Main paper tables use n_null in {10,12}; the importance-matched hard
    null (Appendix G) uses 40; this panel uses 200. Different diagnostics,
    different resolution needs -- state the mapping once (Appendix C)
    rather than let three different n_null values look like an
    inconsistency.
  - Non-rejections are a FEATURE to report, not a failure: a control that
    never flags anything is unfalsifiable; report the count and identity of
    cases where the null passes routinely (small set exists but isn't
    special) as evidence the test can fail when it should.

Recommended scope (per the cost analysis this was derived from): run on TWO
families/models, not four, ~100 valid+found cases each, to keep the total
forward-pass budget reasonable (~100 cases x 200 draws x 2 passes/draw =
40k passes per model).

Usage (HPC):
    python panelB_permutation_pvalues.py --workspace . --model-key qwen_instruct_7b \
        --packs pack_a pack_b --max-examples 60 --max-valid-per-cell 50 \
        --n-null 200 --tag panelB
    python panelB_permutation_pvalues.py --workspace . --model-key gemma2_it_9b \
        --packs pack_a --max-examples 60 --max-valid-per-cell 50 --n-null 200 --tag panelB
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import zlib
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch

import custom_experiment as ce
import phase2_finer_cut as p2


def permutation_null_stats(
    *, model, label_token_ids, bundle, layer_label, layer_idx, cut_size: int,
    pool_positions: List[int], exclude: List[int], correct_label, clean_prob, scrub_prob, harm,
    n_samples: int, rng: random.Random, t_located: float, thr=0.8,
) -> Dict[str, int]:
    """Draws the SAME n_samples null subsets as before and computes BOTH
    statistics from each draw's already-computed scores -- no extra forward
    passes versus a binary-only run, just not throwing away the continuous
    score the moment the qualify() check is done with it:

      hits      -- binary: does the draw dual-QUALIFY (existing statistic)
      count_ge  -- continuous: does the draw's dual_min = min(restore,ablate)
                   meet or exceed the LOCATED cut's own dual_min (t_located)?
                   >= so ties count against the located cut (conservative).
    """
    pool = list(dict.fromkeys(pool_positions))
    exclude_set = set(exclude)
    if len(pool) < cut_size or cut_size == 0:
        return {"hits": -1, "count_ge": -1}
    hits = 0
    count_ge = 0
    for _ in range(n_samples):
        sample = rng.sample(pool, cut_size)
        if set(sample) == exclude_set:
            sample = rng.sample(pool, cut_size)
        rs, as_, ra, aa = p2.joint_scores_for_positions(
            model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
            layer_idx=layer_idx, positions=sample, correct_label=correct_label,
            clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm,
        )
        if p2.qualifies(rs, as_, ra, aa, correct_label, thr):
            hits += 1
        t_null = min(rs if pd.notna(rs) else -9.0, as_ if pd.notna(as_) else -9.0)
        if t_null >= t_located:
            count_ge += 1
    return {"hits": hits, "count_ge": count_ge}


def evaluate_case_pvalue(
    *, model, label_token_ids, bundle, layer_label, n_null, rng, harm_threshold=0.20, thr=0.8,
) -> Dict[str, Any]:
    row = bundle.row
    correct_label = str(row["correct_label"])
    clean_prob = float(bundle.clean_probs[correct_label])
    scrub_prob = float(bundle.scrubbed_probs[correct_label])
    harm = clean_prob - scrub_prob
    valid = bool(bundle.clean_argmax == correct_label and harm >= harm_threshold)
    rec: Dict[str, Any] = {
        "prompt_id": str(row["prompt_id"]), "prompt_family": str(row["prompt_family"]),
        "lexical_pack": str(row["lexical_pack"]), "correct_label": correct_label,
        "valid_case": valid, "harm": harm,
    }
    if not valid:
        rec.update({"cut_found": False})
        return rec
    layer_idx = ce.resolve_layer_index(bundle.num_layers, layer_label)
    cut, rs, as_ = p2.greedy_min_cut(
        model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
        layer_idx=layer_idx, candidate_positions=bundle.relevant_positions, correct_label=correct_label,
        clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm, thr=thr,
    )
    found = len(cut) > 0
    rec["cut_found"] = found
    if not found:
        return rec
    k = len(cut)
    t_located = min(float(rs), float(as_))  # T_i = the located cut's own dual_min
    stats = permutation_null_stats(
        model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
        layer_idx=layer_idx, cut_size=k, pool_positions=bundle.relevant_positions, exclude=cut,
        correct_label=correct_label, clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm,
        n_samples=n_null, rng=rng, t_located=t_located, thr=thr,
    )
    hits, count_ge = stats["hits"], stats["count_ge"]
    p_value = (hits + 1) / (n_null + 1)  # add-one estimator, never raw 0/n (binary, appendix)
    p_value_continuous = (count_ge + 1) / (n_null + 1)  # main-text: rarity of T_null >= T_i
    rec.update({
        "cut_size": float(k), "restore_score": float(rs), "ablate_score": float(as_),
        "t_located": t_located, "null_pool": "relevant_only",
        "n_null_used": n_null, "hits": hits, "p_value_add1": p_value,
        "count_ge": count_ge, "p_value_continuous": p_value_continuous,
        "min_cut_positions_json": json.dumps(cut),
    })
    return rec


def benjamini_hochberg(pvals: pd.Series, q: float = 0.05) -> pd.Series:
    """Standard BH step-up procedure. Returns a boolean Series (same index as
    pvals) of which hypotheses are rejected at FDR level q."""
    m = len(pvals)
    order = pvals.sort_values().index
    ranked = pd.Series(range(1, m + 1), index=order)
    thresh = ranked / m * q
    sorted_p = pvals.loc[order]
    passing = sorted_p <= thresh
    if not passing.any():
        return pd.Series(False, index=pvals.index)
    largest_i = ranked[passing].max()
    reject_idx = ranked[ranked <= largest_i].index
    out = pd.Series(False, index=pvals.index)
    out.loc[reject_idx] = True
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--packs", nargs="+", default=["pack_a", "pack_b"])
    ap.add_argument("--max-examples", type=int, default=60)
    ap.add_argument("--layer-label", default="half")
    ap.add_argument("--n-null", type=int, default=200)
    ap.add_argument("--max-valid-per-cell", type=int, default=50)
    ap.add_argument("--bh-q", type=float, default=0.05)
    ap.add_argument("--load-in-8bit", action="store_true")
    ap.add_argument("--families", nargs="+", default=None)
    ap.add_argument("--tag", default="panelB")
    args = ap.parse_args()

    workspace = Path(args.workspace).resolve()
    rows_all = ce.jsonl_load(workspace / "prompts.jsonl")
    if args.families:
        rows_all = [r for r in rows_all if str(r["prompt_family"]) in set(args.families)]
    ranks = set(range(1, args.max_examples + 1))
    spec = ce.MODEL_SPECS[args.model_key]
    print(f"[panelB] loading {spec['model_id']} (n_null={args.n_null}) ...", flush=True)
    model, tokenizer = ce.load_model_and_tokenizer(str(spec["model_id"]), load_in_8bit=args.load_in_8bit)
    label_token_ids = ce.resolve_single_token_ids(tokenizer, ce.LABELS)
    all_recs: List[Dict[str, Any]] = []
    try:
        for pack in args.packs:
            rng = random.Random(zlib.crc32(f"panelB|{args.model_key}|{pack}".encode()) & 0xFFFFFFFF)
            rows = [r for r in rows_all if int(r["example_rank"]) in ranks and str(r["lexical_pack"]) == pack]
            print(f"[panelB] {args.model_key}/{pack}: {len(rows)} prompts", flush=True)
            n_valid = 0
            for i, row in enumerate(rows):
                if n_valid >= args.max_valid_per_cell:
                    break
                bundle = p2.build_finer_bundle(
                    model=model, tokenizer=tokenizer, label_token_ids=label_token_ids,
                    row=row, layer_labels=[args.layer_label],
                )
                rec = evaluate_case_pvalue(
                    model=model, label_token_ids=label_token_ids, bundle=bundle,
                    layer_label=args.layer_label, n_null=args.n_null, rng=rng,
                )
                if rec.get("cut_found"):
                    n_valid += 1
                rec["model_key"] = args.model_key
                rec["pack"] = pack
                all_recs.append(rec)
                if (i + 1) % 10 == 0:
                    print(f"    ... {i+1}/{len(rows)} (cut_found scored={n_valid})", flush=True)
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(all_recs)
    found = df[df["cut_found"] == True].copy()
    if len(found):
        found["bh_reject"] = benjamini_hochberg(found["p_value_add1"], q=args.bh_q)
        found["bh_reject_continuous"] = benjamini_hochberg(found["p_value_continuous"], q=args.bh_q)
        df = df.merge(found[["prompt_id", "pack", "bh_reject", "bh_reject_continuous"]],
                       on=["prompt_id", "pack"], how="left")

    out_path = workspace / "custom_outputs" / f"{args.tag}_{args.model_key}_pvalues.csv"
    df.to_csv(out_path, index=False)
    n_rejected = int(found["bh_reject"].sum()) if len(found) else 0
    n_rejected_cont = int(found["bh_reject_continuous"].sum()) if len(found) else 0
    summary = {
        "model_key": args.model_key, "n_null": args.n_null, "bh_q": args.bh_q,
        "null_pool": "relevant_only",
        "n_cases_tested": int(len(found)), "n_bh_rejected": n_rejected,
        "n_bh_rejected_continuous": n_rejected_cont,
        "reject_fraction": (n_rejected / len(found)) if len(found) else math.nan,
        "reject_fraction_continuous": (n_rejected_cont / len(found)) if len(found) else math.nan,
        "mean_p_value": float(found["p_value_add1"].mean()) if len(found) else math.nan,
        "mean_p_value_continuous": float(found["p_value_continuous"].mean()) if len(found) else math.nan,
    }
    (workspace / "custom_outputs" / f"{args.tag}_{args.model_key}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[panelB] wrote {out_path}")
    print(f"[panelB] {json.dumps(summary)}")
    print("[panelB] Copy custom_outputs/panelB_*_pvalues.csv back and run viz/panelB_plot.py")


if __name__ == "__main__":
    main()
