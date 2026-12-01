"""This project — Extension E1: port the deep robustness checks onto real data.

Closes the reviewer gap: "your threshold sweep, importance-matched hard null, and
greedy-optimality check only exist on the synthetic benchmark — do they hold on real
datasets?" (experiment_plan.md, Tier 1, E1).

Reuses the exact task-agnostic dual-score primitives already validated on real data:
  - ext4b_freeform_qa.{encode,target_prob,sc}  — restore/ablate patch + normalized delta
  - ext5_task_diversity.BUILDERS               — hotpot / gsm8k real-item builders
  - a local `build_squad` shim that reformats ext4b_freeform_qa.build_items into the
    same {pre,ctx,corrupt,post,start,span_text,distr_text,tgt} item schema so the same
    cut/null engine below works for all three datasets.
  - the enlarged-pool / control-only null design from ext4c/ext5 (pre-span uncontaminated
    tokens verified diff<=1e-3 at the patch layer).

Per valid case, this module additionally runs the three synthetic-benchmark diagnostics
from hardnull_greedyval.py + stats_rigor.py, on real text:

  1. THRESHOLD SENSITIVITY (exact, not the pooled-CSV approximation used for the synthetic
     re-analysis). The greedy forward-selection ORDER never depends on the qualification
     threshold `thr` (it maximizes min(restore,ablate) at every step, then only the STOPPING
     rule reads `thr`). So a single greedy trajectory recorded once, to the full span, lets us
     read off the exact cut_found/cut_size at every threshold in the sweep grid as "the first
     prefix of the trajectory that clears th" -- no re-running the search per threshold.
  2. IMPORTANCE-MATCHED HARD NULL: rank span positions by single-position importance
     min(restore_1,ablate_1); draw the null ONLY from the top-2k most important positions.
     Also records whether the top-k-importance set itself dual-qualifies.
  3. EXHAUSTIVE GREEDY-OPTIMALITY CHECK: for cases with located cut size k<=3, exhaustively
     test all size-(k-1) subsets of the span; greedy is the true minimum iff none qualifies.

Also keeps the standard relevant-pool / enlarged-pool / control-only permutation nulls (same
semantics as ext4c/ext5) for direct comparability with the paper's existing real-data cells.

Outputs one CSV per (task, model, shard) under custom_outputs/e1_* and a per-model summary
JSON. Run `summarize_e1.py` afterwards (or via run_e1.sh) for the consolidated cross-cell
report + markdown table.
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
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

import custom_experiment as ce
import ext4b_freeform_qa as e4
import ext5_task_diversity as e5

DEFAULT_THR = 0.8
HARM = 0.20
THRESHOLD_GRID = [0.60, 0.70, 0.75, 0.80, 0.85, 0.90]


# ----------------------------- SQuAD item shim (matches ext5's item schema) -----------------------------

def build_squad(tok, n_target: int, shard: int) -> List[Dict[str, Any]]:
    """Reformats ext4b_freeform_qa.build_items (SQuAD) into the
    {pre,ctx,corrupt,post,start,span_text,distr_text,tgt} schema shared by
    ext5_task_diversity.BUILDERS, so the same cut/null engine below is task-agnostic."""
    raw = e4.build_items(tok, n_target, shard)
    pre = "Read the passage and answer the question with the exact answer span.\n\nPassage: "
    items = []
    for it in raw:
        items.append({
            "pre": pre, "ctx": it["ctx"], "corrupt": it["corrupt"],
            "post": f"\n\nQuestion: {it['q']}\nAnswer:",
            "start": it["start"], "span_text": it["gold"], "distr_text": it["distr"],
            "tgt": it["gold_ft"],
        })
    return items


BUILDERS = {"squad": build_squad, "hotpot": e5.build_hotpot, "gsm8k": e5.build_gsm8k}


# ----------------------------- threshold-independent qualification -----------------------------

def qualifies_thr(rs: float, as_: float, ra, aa, tgt, thr: float) -> bool:
    return bool(pd.notna(rs) and pd.notna(as_) and rs >= thr and as_ >= thr and ra == tgt and aa != tgt)


# ----------------------------- single greedy trajectory (threshold-free order) -----------------------------

def greedy_trace(*, model, L, ec, es, ch, sh, span: Sequence[int], tgt, clean_p, scrub_p, harm,
                  max_cut: int) -> List[Dict[str, Any]]:
    """One greedy forward-selection pass over the FULL span (bounded by max_cut), recording
    (positions, rs, as_, ra, aa) at every cumulative size. The selection rule (argmax
    min(restore,ablate)) does not depend on any threshold, so this single trace is exact
    for every threshold in THRESHOLD_GRID, not an approximation."""
    chosen: List[int] = []
    remaining = list(span)
    cap = min(max_cut, len(span))
    trace: List[Dict[str, Any]] = []
    while remaining and len(chosen) < cap:
        best_pos, best_min, best_scores = None, -math.inf, None
        for pp in remaining:
            rs, as_, ra, aa = e4.sc(model, L, ec, es, ch, sh, chosen + [pp], tgt, clean_p, scrub_p, harm)
            mm = min(rs if pd.notna(rs) else -9.0, as_ if pd.notna(as_) else -9.0)
            if mm > best_min:
                best_min, best_pos, best_scores = mm, pp, (rs, as_, ra, aa)
        chosen.append(best_pos)
        remaining.remove(best_pos)
        rs, as_, ra, aa = best_scores
        trace.append({"positions": list(chosen), "size": len(chosen), "rs": rs, "as_": as_, "ra": ra, "aa": aa})
    return trace


def first_qualifying_step(trace: List[Dict[str, Any]], tgt, thr: float) -> Optional[Dict[str, Any]]:
    for step in trace:
        if qualifies_thr(step["rs"], step["as_"], step["ra"], step["aa"], tgt, thr):
            return step
    return None


# ----------------------------- per-case diagnostics -----------------------------

def null_rate(*, model, L, ec, es, ch, sh, pool: Sequence[int], k: int, tgt, clean_p, scrub_p, harm,
              n: int, rng: random.Random, exclude: Optional[Sequence[int]] = None) -> float:
    pool = list(dict.fromkeys(pool))
    if len(pool) < k or k == 0:
        return math.nan
    exclude_set = set(exclude) if exclude else None
    q = 0
    for _ in range(n):
        samp = rng.sample(pool, k)
        if exclude_set is not None and set(samp) == exclude_set:
            samp = rng.sample(pool, k)
        rs, as_, ra, aa = e4.sc(model, L, ec, es, ch, sh, samp, tgt, clean_p, scrub_p, harm)
        q += int(qualifies_thr(rs, as_, ra, aa, tgt, DEFAULT_THR))
    return q / n


def evaluate_case_e1(*, model, L, ec, es, ch, sh, span: Sequence[int], tgt, clean_p, scrub_p, harm,
                      rng: random.Random, n_null: int, n_control: int, max_cut: int, max_combos: int,
                      control_candidates: Sequence[int]) -> Dict[str, Any]:
    span = list(span)
    trace = greedy_trace(model=model, L=L, ec=ec, es=es, ch=ch, sh=sh, span=span, tgt=tgt,
                          clean_p=clean_p, scrub_p=scrub_p, harm=harm, max_cut=max_cut)
    rec: Dict[str, Any] = {"n_ev": len(span), "harm": harm}

    # (1) exact threshold sensitivity from the single trace
    for th in THRESHOLD_GRID:
        step = first_qualifying_step(trace, tgt, th)
        rec[f"th{th}_found"] = step is not None
        rec[f"th{th}_size"] = float(step["size"]) if step is not None else math.nan

    # located cut = the paper's default threshold (0.8)
    default_step = first_qualifying_step(trace, tgt, DEFAULT_THR)
    found = default_step is not None
    rec["cut_found"] = found
    if not found:
        rec.update({
            "cut_size": math.nan, "narrow": False, "restore_score": math.nan, "ablate_score": math.nan,
            "null_relevant": math.nan, "null_enlarged": math.nan, "null_control_only": math.nan,
            "null_importance_matched": math.nan, "importance_pool_size": math.nan,
            "topk_importance_qualifies": None, "greedy_is_true_min": None,
        })
        return rec

    cut = default_step["positions"]
    k = len(cut)
    rec.update({"cut_size": float(k), "narrow": bool(k <= 2),
                "restore_score": float(default_step["rs"]), "ablate_score": float(default_step["as_"])})

    # (standard nulls, mirrors ext4c/ext5) relevant-pool / enlarged-pool / control-only
    n_ctrl = min(n_control, len(control_candidates))
    controls = rng.sample(list(control_candidates), n_ctrl) if n_ctrl > 0 else []
    enlarged_pool = sorted(set(span) | set(controls))
    rec["null_relevant"] = null_rate(model=model, L=L, ec=ec, es=es, ch=ch, sh=sh, pool=span, k=k,
                                      tgt=tgt, clean_p=clean_p, scrub_p=scrub_p, harm=harm,
                                      n=n_null, rng=rng, exclude=cut)
    rec["null_enlarged"] = null_rate(model=model, L=L, ec=ec, es=es, ch=ch, sh=sh, pool=enlarged_pool, k=k,
                                      tgt=tgt, clean_p=clean_p, scrub_p=scrub_p, harm=harm,
                                      n=n_null, rng=rng, exclude=cut)
    rec["null_control_only"] = null_rate(model=model, L=L, ec=ec, es=es, ch=ch, sh=sh, pool=controls, k=k,
                                          tgt=tgt, clean_p=clean_p, scrub_p=scrub_p, harm=harm,
                                          n=n_null, rng=rng)

    # (2) importance-matched hard null + top-k-importance baseline
    imp: Dict[int, float] = {}
    for pos in span:
        rs, as_, ra, aa = e4.sc(model, L, ec, es, ch, sh, [pos], tgt, clean_p, scrub_p, harm)
        imp[pos] = min(rs if pd.notna(rs) else -9.0, as_ if pd.notna(as_) else -9.0)
    ranked = [p for p, _ in sorted(imp.items(), key=lambda kv: kv[1], reverse=True)]
    m = min(len(ranked), max(2 * k, k + 1))
    hard_pool = ranked[:m]
    if len(hard_pool) > k:
        rec["null_importance_matched"] = null_rate(
            model=model, L=L, ec=ec, es=es, ch=ch, sh=sh, pool=hard_pool, k=k, tgt=tgt,
            clean_p=clean_p, scrub_p=scrub_p, harm=harm, n=n_null, rng=rng, exclude=cut,
        )
    else:
        rec["null_importance_matched"] = math.nan
    rec["importance_pool_size"] = len(hard_pool)
    topk = ranked[:k]
    if len(topk) == k:
        rs, as_, ra, aa = e4.sc(model, L, ec, es, ch, sh, topk, tgt, clean_p, scrub_p, harm)
        rec["topk_importance_qualifies"] = bool(qualifies_thr(rs, as_, ra, aa, tgt, DEFAULT_THR))
    else:
        rec["topk_importance_qualifies"] = None

    # (3) exhaustive greedy-optimality check (k<=3, bounded combos)
    if k == 1:
        rec["greedy_is_true_min"] = True
    elif k in (2, 3) and comb(len(span), k - 1) <= max_combos:
        is_min = True
        for sub in combinations(span, k - 1):
            rs, as_, ra, aa = e4.sc(model, L, ec, es, ch, sh, list(sub), tgt, clean_p, scrub_p, harm)
            if qualifies_thr(rs, as_, ra, aa, tgt, DEFAULT_THR):
                is_min = False
                break
        rec["greedy_is_true_min"] = is_min
    else:
        rec["greedy_is_true_min"] = None
    return rec


# ----------------------------- per-shard driver -----------------------------

def run_shard(*, model, tok, L, items, max_valid, n_null, n_control, max_cut, max_combos, rng):
    recs = []
    nv = ncorr = nseen = 0
    dev = ce.model_input_device(model)
    for it in items:
        if nv >= max_valid:
            break
        nseen += 1
        ec = e4.encode(tok, dev, it["pre"], it["ctx"], it["post"], it["start"], it["span_text"])
        es = e4.encode(tok, dev, it["pre"], it["corrupt"], it["post"], it["start"], it["distr_text"])
        if ec is None or es is None or ec.prompt_len != es.prompt_len or ec.evidence_positions != es.evidence_positions:
            continue
        tgt = it["tgt"]
        clean_p, c_arg, ch = e4.target_prob(model, ec, tgt, L, True)
        scrub_p, s_arg, sh = e4.target_prob(model, es, tgt, L, True)
        if c_arg == tgt:
            ncorr += 1
        harm = clean_p - scrub_p
        if not (c_arg == tgt and harm >= HARM):
            continue
        nv += 1
        span = ec.evidence_positions
        span_min = min(span)
        pre_len = len(tok(it["pre"], add_special_tokens=False)["input_ids"])
        diff = np.linalg.norm(ch - sh, axis=1)
        control_candidates = [p for p in range(pre_len, span_min) if p not in span and diff[p] <= 1e-3]
        rec = evaluate_case_e1(model=model, L=L, ec=ec, es=es, ch=ch, sh=sh, span=span, tgt=tgt,
                                clean_p=clean_p, scrub_p=scrub_p, harm=harm, rng=rng,
                                n_null=n_null, n_control=n_control, max_cut=max_cut, max_combos=max_combos,
                                control_candidates=control_candidates)
        recs.append(rec)
        if nv % 10 == 0:
            print(f"      valid={nv} (seen {nseen}, clean_correct {ncorr})", flush=True)
    return pd.DataFrame(recs), nseen, ncorr


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def summarize_shard(df: pd.DataFrame) -> Dict[str, Any]:
    if not len(df):
        return {"n_valid": 0}
    found = df[df["cut_found"]]
    s: Dict[str, Any] = {
        "n_valid": int(len(df)),
        "cut_found_rate": float(df["cut_found"].mean()),
        "narrow_rate": float(df["narrow"].mean()),
        "mean_cut_size": float(found["cut_size"].mean()) if len(found) else math.nan,
        "mean_n_ev": float(df["n_ev"].mean()),
        "mean_null_relevant": float(found["null_relevant"].mean()) if len(found) else math.nan,
        "mean_null_enlarged": float(found["null_enlarged"].mean()) if len(found) else math.nan,
        "mean_null_control_only": float(found["null_control_only"].mean()) if len(found) else math.nan,
        "mean_null_importance_matched": float(found["null_importance_matched"].mean()) if len(found) else math.nan,
        "topk_importance_qualify_rate": float(found["topk_importance_qualifies"].dropna().mean())
        if len(found) and found["topk_importance_qualifies"].notna().any() else math.nan,
    }
    gtm = found["greedy_is_true_min"].dropna() if len(found) else pd.Series([], dtype=object)
    s["greedy_true_min_rate"] = float(gtm.mean()) if len(gtm) else math.nan
    s["n_greedy_checked"] = int(len(gtm))
    grid = {}
    for th in THRESHOLD_GRID:
        col_f, col_s = f"th{th}_found", f"th{th}_size"
        k = int(df[col_f].sum())
        n = len(df)
        sub = df[df[col_f]]
        grid[str(th)] = {
            "cut_found_rate": round(k / n, 4) if n else math.nan,
            "cut_found_ci95": [round(c, 4) for c in wilson(k, n)],
            "mean_cut_size": round(float(sub[col_s].mean()), 3) if k else None,
            "narrow_rate": round(float((sub[col_s] <= 2).mean()), 4) if k else None,
            "n_valid": n,
        }
    s["threshold_grid"] = grid
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--task", required=True, choices=list(BUILDERS))
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--shards", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--n-items", type=int, default=600)
    ap.add_argument("--max-valid", type=int, default=40, help="valid cases per shard (2 shards -> n>=60/cell)")
    ap.add_argument("--layer-label", default="half")
    ap.add_argument("--n-null", type=int, default=30)
    ap.add_argument("--n-control", type=int, default=16)
    ap.add_argument("--max-cut", type=int, default=6)
    ap.add_argument("--max-combos", type=int, default=600)
    ap.add_argument("--tag", default="e1")
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    spec = ce.MODEL_SPECS[args.model_key]
    print(f"[e1:{args.task}] loading {spec['model_id']} ...", flush=True)
    model, tok = ce.load_model_and_tokenizer(str(spec["model_id"]))
    L = ce.resolve_layer_index(len(ce.resolve_decoder_layers(model)), args.layer_label)
    rng = random.Random(zlib.crc32(f"e1|{args.task}|{args.model_key}".encode()) & 0xFFFFFFFF)
    cell: Dict[str, Any] = {"task": args.task, "model_key": args.model_key, "model_family": spec["model_family"],
                             "parameter_scale": spec["parameter_scale"]}
    try:
        for shard in args.shards:
            items = BUILDERS[args.task](tok, args.n_items, shard)
            print(f"[e1:{args.task}] {args.model_key} shard{shard}: {len(items)} items", flush=True)
            df, nseen, ncorr = run_shard(model=model, tok=tok, L=L, items=items, max_valid=args.max_valid,
                                          n_null=args.n_null, n_control=args.n_control, max_cut=args.max_cut,
                                          max_combos=args.max_combos, rng=rng)
            df.to_csv(ws / "custom_outputs" / f"{args.tag}_{args.task}_{args.model_key}_shard{shard}.csv", index=False)
            s = summarize_shard(df)
            s["n_seen"] = nseen
            s["n_clean_correct"] = ncorr
            cell[f"shard{shard}"] = s
            if s.get("n_valid"):
                print(f"  [{args.task}/{args.model_key}/shard{shard}] valid={s['n_valid']} "
                      f"cut_found@0.8={s['cut_found_rate']:.2f} narrow={s['narrow_rate']:.2f} "
                      f"size={s['mean_cut_size']:.2f} null_rel={s['mean_null_relevant']:.3f} "
                      f"null_hard={s['mean_null_importance_matched']:.3f} "
                      f"greedy_true_min={s['greedy_true_min_rate']:.2f} (n={s['n_greedy_checked']})", flush=True)
            else:
                print(f"  [{args.task}/{args.model_key}/shard{shard}] NO VALID CASES", flush=True)
    finally:
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    out = ws / "custom_outputs" / f"{args.tag}_{args.task}_{args.model_key}_summary.json"
    out.write_text(json.dumps(cell, indent=2), encoding="utf-8")
    print(f"[e1:{args.task}] wrote {out}")


if __name__ == "__main__":
    main()
