"""Statistical-robustness controls for the minimal-causal-cut result.

Reuses phase2_finer_cut primitives EXACTLY (same qualification, same patch site) and adds three
additional controls on the primary controlled-benchmark cells:

  (1) IMPORTANCE-MATCHED HARD NULL. The existing null draws size-k random subsets from the
      relevant positions. This adds a null that controls for each
      position's MARGINAL causal strength, i.e. "is the located cut special beyond just collecting
      the individually-strongest positions?" We rank every candidate position by its single-position
      importance = min(restore_1, ablate_1), then draw the size-k null ONLY from the top-m most
      important positions (m = 2k). If the located dual-cut still beats this importance-matched null,
      the effect is not explained by marginal importance. We also record the top-k-importance set's
      own dual-qualify rate (the "greedy-by-importance" baseline).

  (2) GREEDY-vs-EXHAUSTIVE VALIDATION. For cases whose greedy cut size k is small (k<=3) and whose
      relevant pool is modest, we exhaustively test ALL size-(k-1) subsets: if none qualifies, the
      greedy k is the TRUE minimum for that case (greedy did not overshoot). We report the fraction
      of checked cases where greedy = exhaustive minimum.

  (3) LARGER n_null (default 100) for tight per-case null-rate CIs on the scored cases.

Outputs one CSV per (model,pack) under custom_outputs/hardnull_* and a summary JSON.
Runtime is bounded by --max-valid-per-cell (default 40) since each case now costs more passes.
"""
from __future__ import annotations
import argparse, gc, json, math, random, zlib
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List

import numpy as np, pandas as pd, torch
import custom_experiment as ce
import phase2_finer_cut as p2


def single_position_importance(*, model, label_token_ids, bundle, layer_label, layer_idx,
                               positions, correct_label, clean_prob, scrub_prob, harm):
    """min(restore,ablate) for each position alone -> marginal causal strength ranking."""
    imp = {}
    for pos in positions:
        rs, as_, ra, aa = p2.joint_scores_for_positions(
            model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
            layer_idx=layer_idx, positions=[pos], correct_label=correct_label,
            clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm)
        m = min(rs if pd.notna(rs) else -9.0, as_ if pd.notna(as_) else -9.0)
        imp[pos] = float(m)
    return imp


def importance_matched_null(*, model, label_token_ids, bundle, layer_label, layer_idx, cut_size,
                            ranked_positions, exclude, correct_label, clean_prob, scrub_prob, harm,
                            n_samples, rng, thr=0.8):
    """Draw size-k subsets ONLY from the top-(2k) most important positions."""
    m = min(len(ranked_positions), max(2 * cut_size, cut_size))
    pool = ranked_positions[:m]
    if len(pool) <= cut_size:  # cannot form a non-trivial null (pool is basically the cut)
        return math.nan, len(pool)
    exclude_set = set(exclude); qual = 0
    for _ in range(n_samples):
        sample = rng.sample(pool, cut_size)
        if set(sample) == exclude_set:
            sample = rng.sample(pool, cut_size)
        rs, as_, ra, aa = p2.joint_scores_for_positions(
            model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
            layer_idx=layer_idx, positions=sample, correct_label=correct_label,
            clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm)
        if p2.qualifies(rs, as_, ra, aa, correct_label, thr):
            qual += 1
    return qual / n_samples, len(pool)


def topk_importance_qualifies(*, model, label_token_ids, bundle, layer_label, layer_idx, cut_size,
                              ranked_positions, correct_label, clean_prob, scrub_prob, harm, thr=0.8):
    """Does the size-k set of individually-most-important positions dual-qualify?"""
    topk = ranked_positions[:cut_size]
    if len(topk) < cut_size:
        return False
    rs, as_, ra, aa = p2.joint_scores_for_positions(
        model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
        layer_idx=layer_idx, positions=topk, correct_label=correct_label,
        clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm)
    return bool(p2.qualifies(rs, as_, ra, aa, correct_label, thr))


def greedy_is_true_min(*, model, label_token_ids, bundle, layer_label, layer_idx, cut, pool,
                       correct_label, clean_prob, scrub_prob, harm, thr=0.8, max_combos=600):
    """Exhaustively test all size-(k-1) subsets of the pool; greedy k is the true minimum
    iff NONE of them qualifies. Only run when k<=3 and the number of size-(k-1) subsets is
    bounded (max_combos) so cost stays reasonable (k=2 -> ~|pool| passes; k=3 -> ~C(|pool|,2))."""
    k = len(cut)
    if k == 0 or k > 3:
        return None  # not checked
    if k == 1:
        return True  # singleton is trivially minimal (empty set cannot rescue+sever)
    from math import comb
    if comb(len(pool), k - 1) > max_combos:
        return None  # too many subsets to check within budget
    for sub in combinations(pool, k - 1):
        rs, as_, ra, aa = p2.joint_scores_for_positions(
            model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
            layer_idx=layer_idx, positions=list(sub), correct_label=correct_label,
            clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm)
        if p2.qualifies(rs, as_, ra, aa, correct_label, thr):
            return False  # a smaller set qualifies -> greedy overshot
    return True


def evaluate_case_hardnull(*, model, label_token_ids, bundle, layer_label, n_null, rng, thr=0.8):
    row = bundle.row
    correct_label = str(row["correct_label"])
    clean_prob = float(bundle.clean_probs[correct_label])
    scrub_prob = float(bundle.scrubbed_probs[correct_label])
    harm = clean_prob - scrub_prob
    valid = bool(bundle.clean_argmax == correct_label and harm >= 0.20)
    layer_idx = ce.resolve_layer_index(bundle.num_layers, layer_label)
    rec = {"prompt_id": str(row["prompt_id"]), "prompt_family": str(row["prompt_family"]),
           "lexical_pack": str(row["lexical_pack"]), "correct_label": correct_label,
           "clean_correct": bool(bundle.clean_argmax == correct_label), "harm": harm,
           "valid_case": valid, "n_relevant_positions": len(bundle.relevant_positions)}
    if not valid:
        rec.update({"cut_found": False, "pos_min_cut_size": math.nan})
        return rec
    cut, rs, as_ = p2.greedy_min_cut(
        model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
        layer_idx=layer_idx, candidate_positions=bundle.relevant_positions, correct_label=correct_label,
        clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm, thr=thr)
    found = len(cut) > 0
    k = len(cut)
    rec.update({"cut_found": found, "pos_min_cut_size": float(k) if found else math.nan,
                "restore_score": float(rs) if found else math.nan,
                "ablate_score": float(as_) if found else math.nan})
    if not found:
        return rec
    # rank positions by marginal importance
    imp = single_position_importance(
        model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
        layer_idx=layer_idx, positions=bundle.relevant_positions, correct_label=correct_label,
        clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm)
    ranked = [p for p, _ in sorted(imp.items(), key=lambda kv: kv[1], reverse=True)]
    # (1) importance-matched hard null + top-k-importance baseline
    hard_null, hard_pool = importance_matched_null(
        model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
        layer_idx=layer_idx, cut_size=k, ranked_positions=ranked, exclude=cut,
        correct_label=correct_label, clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm,
        n_samples=n_null, rng=rng, thr=thr)
    topk_qual = topk_importance_qualifies(
        model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
        layer_idx=layer_idx, cut_size=k, ranked_positions=ranked, correct_label=correct_label,
        clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm, thr=thr)
    # standard relevant-pool null at larger n for a tight per-case CI
    rel_null = p2.permutation_null(
        model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
        layer_idx=layer_idx, cut_size=k, pool_positions=bundle.relevant_positions, exclude=cut,
        correct_label=correct_label, clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm,
        n_samples=n_null, rng=rng, thr=thr)
    # (2) greedy = true minimum?
    gtm = greedy_is_true_min(
        model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
        layer_idx=layer_idx, cut=cut, pool=bundle.relevant_positions, correct_label=correct_label,
        clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm, thr=thr)
    rec.update({"null_relevant_qualify_rate": rel_null,
                "null_importance_matched_rate": hard_null, "importance_pool_size": hard_pool,
                "topk_importance_qualifies": topk_qual,
                "greedy_is_true_min": gtm, "n_null_used": n_null})
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--packs", nargs="+", default=["pack_a", "pack_b"])
    ap.add_argument("--max-examples", type=int, default=60)
    ap.add_argument("--layer-label", default="half")
    ap.add_argument("--n-null", type=int, default=100)
    ap.add_argument("--max-valid-per-cell", type=int, default=40)
    ap.add_argument("--tag", default="hardnull")
    args = ap.parse_args()

    workspace = Path(args.workspace).resolve()
    rows_all = ce.jsonl_load(workspace / "prompts.jsonl")
    ranks = set(range(1, args.max_examples + 1))
    spec = ce.MODEL_SPECS[args.model_key]
    print(f"[hardnull] loading {spec['model_id']} ...", flush=True)
    model, tokenizer = ce.load_model_and_tokenizer(str(spec["model_id"]))
    label_token_ids = ce.resolve_single_token_ids(tokenizer, ce.LABELS)
    summaries = {}
    try:
        for pack in args.packs:
            rng = random.Random(zlib.crc32(f"reb|{args.model_key}|{pack}".encode()) & 0xFFFFFFFF)
            rows = [r for r in rows_all if int(r["example_rank"]) in ranks and str(r["lexical_pack"]) == pack]
            recs = []; n_valid = 0
            for i, row in enumerate(rows):
                bundle = p2.build_finer_bundle(model=model, tokenizer=tokenizer,
                                               label_token_ids=label_token_ids, row=row,
                                               layer_labels=[args.layer_label])
                correct = str(row["correct_label"])
                harm = float(bundle.clean_probs[correct]) - float(bundle.scrubbed_probs[correct])
                pre_valid = bundle.clean_argmax == correct and harm >= 0.20
                if pre_valid and n_valid >= args.max_valid_per_cell:
                    continue
                rec = evaluate_case_hardnull(model=model, label_token_ids=label_token_ids,
                                             bundle=bundle, layer_label=args.layer_label,
                                             n_null=args.n_null, rng=rng)
                if rec["valid_case"]:
                    n_valid += 1
                rec.update({"model_key": args.model_key, "parameter_scale": spec["parameter_scale"],
                            "model_family": spec["model_family"]})
                recs.append(rec)
                if (i + 1) % 20 == 0:
                    print(f"    ... {i+1}/{len(rows)} valid={n_valid}", flush=True)
            df = pd.DataFrame(recs)
            df.to_csv(workspace / "custom_outputs" / f"{args.tag}_{args.model_key}_{pack}_cases.csv", index=False)
            found = df[(df["valid_case"] == True) & (df["cut_found"] == True)]
            gtm = found["greedy_is_true_min"].dropna() if "greedy_is_true_min" in found else pd.Series([], dtype=object)
            s = {"n_valid": int((df["valid_case"] == True).sum()), "n_found": int(len(found)),
                 "mean_cut_size": float(found["pos_min_cut_size"].mean()) if len(found) else None,
                 "mean_null_relevant": float(found["null_relevant_qualify_rate"].mean()) if len(found) else None,
                 "mean_null_importance_matched": float(found["null_importance_matched_rate"].mean()) if len(found) else None,
                 "topk_importance_qualify_rate": float(found["topk_importance_qualifies"].mean()) if len(found) else None,
                 "greedy_true_min_rate": float(gtm.mean()) if len(gtm) else None,
                 "n_greedy_checked": int(len(gtm))}
            summaries[pack] = s
            print(f"    [{pack}] {json.dumps(s)}", flush=True)
    finally:
        del model, tokenizer; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    out = workspace / "custom_outputs" / f"{args.tag}_{args.model_key}_summary.json"
    out.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"[hardnull] wrote {out}")


if __name__ == "__main__":
    main()
