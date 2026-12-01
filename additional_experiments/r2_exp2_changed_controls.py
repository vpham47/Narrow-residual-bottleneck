"""R2 Experiment 2: real-data controls drawn from positions the corruption actually changes.

Background: an earlier control-only null draws from pre-span tokens, and
the code keeps only those whose clean/corrupted layer-L difference is <= 1e-3
(ext4c_freeform_qa_pool.py, ext5_task_diversity.py). Under causal attention those states are
identical in both runs, so patching them is a no-op and the 0.000 rate is guaranteed. Mixing them
into the enlarged null also makes that null easier to beat.

This script reruns the Table 5 cells with the paper's exact items, prompts, admissibility filter,
layer and greedy cut search (over the gold span, max 4 positions), and replaces the nulls with
size-matched random sets drawn ONLY from positions whose layer-L state differs between the clean
and corrupted runs:

  changed_enlarged  span + every changed context position after the span (the corrected version
                    of the paper's enlarged null; no unchanged positions)
  changed_post      changed context positions after the span (never the span itself)
  changed_near      the first --near-window changed positions right after the span: the changed
                    positions closest to the evidence, the hardest control
  old_control       the paper's control-only null, reproduced (pre-span, diff <= 1e-3), with its
                    restore/ablate scores recorded to show it is a no-op

For every case it also records the size of the clean-vs-corrupted difference per region
(instruction, pre-span context, span, post-span context, question/answer prompt, final position):
the direct check.

Output: $R2_OUT/r2exp2_<task>_<model>_shard<k>.jsonl (one line per item seen-and-admissible;
resumable by item index).
"""
from __future__ import annotations

import argparse
import gc
import math
import time
from typing import Any, Dict, List

import r2_common as r2
from r2_common import rc

rc.use_main_experiment()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import custom_experiment as ce  # noqa: E402
import ext4b_freeform_qa as e4  # noqa: E402
import ext5_task_diversity as e5  # noqa: E402

THR = 0.8
HARM = 0.20
EPS = 1e-3
SQUAD_PRE = "Read the passage and answer the question with the exact answer span.\n\nPassage: "


def build(task: str, tok, n_items: int, shard: int) -> List[Dict[str, Any]]:
    if task == "squad":  # same builder and prompt as ext4c (Table 5 SQuAD rows)
        out = []
        for it in e4.build_items(tok, n_items, shard):
            out.append({"pre": SQUAD_PRE, "ctx": it["ctx"], "corrupt": it["corrupt"],
                        "post": f"\n\nQuestion: {it['q']}\nAnswer:", "start": it["start"],
                        "span_text": it["gold"], "distr_text": it["distr"], "tgt": it["gold_ft"]})
        return out
    return e5.BUILDERS[task](tok, n_items, shard)


def regions(tok, it, T: int, span: List[int]) -> Dict[str, List[int]]:
    full = it["pre"] + it["ctx"] + it["post"]
    offs = tok(full, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    ctx_end_char = len(it["pre"]) + len(it["ctx"])
    ctx_end = next((i for i, (a, _) in enumerate(offs) if a >= ctx_end_char), T)
    pre_len = len(tok(it["pre"], add_special_tokens=False)["input_ids"])  # as in the paper
    s0, s1 = min(span), max(span)
    return {
        "instruction": list(range(0, min(pre_len, s0))),
        "pre_span_context": [p for p in range(pre_len, s0)],
        "span": list(span),
        "post_span_context": [p for p in range(s1 + 1, ctx_end) if p not in span],
        "question_and_prompt": list(range(max(ctx_end, s1 + 1), T - 1)),
        "final_position": [T - 1],
    }


def diff_stats(diff: np.ndarray, pos: List[int]) -> Dict[str, Any]:
    if not pos:
        return {"n": 0}
    d = diff[pos]
    return {"n": len(pos), "mean": float(d.mean()), "max": float(d.max()),
            "frac_changed": float((d > EPS).mean())}


def null_draws(model, L, ec, es, ch, sh, pool, k, tgt, clean_p, scrub_p, harm, n, rng) -> Dict[str, Any]:
    if len(pool) < k or k == 0:
        return {"pool_size": len(pool), "rate": None}
    q, rs_l, as_l = 0, [], []
    for _ in range(n):
        samp = rng.sample(pool, k)
        rs, as_, ra, aa = e4.sc(model, L, ec, es, ch, sh, samp, tgt, clean_p, scrub_p, harm)
        q += int(e4.qual(rs, as_, ra, aa, tgt))
        rs_l.append(float(rs) if pd.notna(rs) else math.nan)
        as_l.append(float(as_) if pd.notna(as_) else math.nan)
    return {"pool_size": len(pool), "rate": q / n, "n_draws": n,
            "mean_restore": float(np.nanmean(rs_l)), "mean_ablate": float(np.nanmean(as_l)),
            "mean_abs_restore": float(np.nanmean(np.abs(rs_l))), "mean_abs_ablate": float(np.nanmean(np.abs(as_l)))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["squad", "hotpot", "gsm8k", "nq"])
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--shards", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--n-items", type=int, default=600)
    ap.add_argument("--max-valid", type=int, default=40, help="admissible cases per shard")
    ap.add_argument("--layer-label", default="half")
    ap.add_argument("--max-cut", type=int, default=4)
    ap.add_argument("--n-null", type=int, default=20)
    ap.add_argument("--n-null-old", type=int, default=5)
    ap.add_argument("--near-window", type=int, default=10)
    ap.add_argument("--tag", default="r2exp2")
    args = ap.parse_args()
    out = r2.ensure_out()
    spec = ce.MODEL_SPECS[args.model_key]
    print(f"[r2exp2:{args.task}] loading {spec['model_id']}", flush=True)
    model, tok = ce.load_model_and_tokenizer(str(spec["model_id"]))
    L = ce.resolve_layer_index(len(ce.resolve_decoder_layers(model)), args.layer_label)
    dev = ce.model_input_device(model)
    try:
        for shard in args.shards:
            dst = out / f"{args.tag}_{args.task}_{args.model_key}_shard{shard}.jsonl"
            prev = rc.jsonl_read(dst)
            done = {int(r["item_index"]) for r in prev}
            nv = sum(1 for r in prev if r.get("valid"))
            items = build(args.task, tok, args.n_items, shard)
            print(f"[r2exp2:{args.task}] {args.model_key} shard{shard}: {len(items)} items, layer {L}, "
                  f"resume {len(done)} seen / {nv} valid", flush=True)
            for idx, it in enumerate(items):
                if nv >= args.max_valid:
                    break
                if idx in done:
                    continue
                t0 = time.time()
                ec = e4.encode(tok, dev, it["pre"], it["ctx"], it["post"], it["start"], it["span_text"])
                es = e4.encode(tok, dev, it["pre"], it["corrupt"], it["post"], it["start"], it["distr_text"])
                base = {"item_index": idx, "shard": shard, "task": args.task, "model_key": args.model_key, "layer": L}
                if ec is None or es is None or ec.prompt_len != es.prompt_len or ec.evidence_positions != es.evidence_positions:
                    rc.jsonl_append(dst, {**base, "valid": False, "reason": "misaligned"})
                    continue
                tgt = it["tgt"]
                clean_p, c_arg, ch = e4.target_prob(model, ec, tgt, L, True)
                scrub_p, s_arg, sh = e4.target_prob(model, es, tgt, L, True)
                harm = clean_p - scrub_p
                if not (c_arg == tgt and harm >= HARM):
                    rc.jsonl_append(dst, {**base, "valid": False, "reason": "inadmissible",
                                          "clean_correct": c_arg == tgt, "harm": harm})
                    continue
                nv += 1
                span = list(ec.evidence_positions)
                T = ec.prompt_len
                diff = np.linalg.norm(ch - sh, axis=1)
                reg = regions(tok, it, T, span)
                # greedy dual cut over the span: identical to ext4c / ext5
                chosen, remaining, cut = [], list(span), []
                while remaining and len(chosen) < args.max_cut:
                    best, bm, bs = None, -math.inf, None
                    for pp in remaining:
                        rs, as_, ra, aa = e4.sc(model, L, ec, es, ch, sh, chosen + [pp], tgt, clean_p, scrub_p, harm)
                        mm = min(rs if pd.notna(rs) else -9, as_ if pd.notna(as_) else -9)
                        if mm > bm:
                            bm, best, bs = mm, pp, (rs, as_, ra, aa)
                    chosen.append(best)
                    remaining.remove(best)
                    if e4.qual(*bs, tgt):
                        cut = list(chosen)
                        break
                k = len(cut)
                rec: Dict[str, Any] = {**base, "valid": True, "harm": harm, "clean_p": clean_p, "prompt_len": T,
                                       "span": span, "cut_found": k > 0, "cut": sorted(cut), "cut_size": k,
                                       "diff_by_region": {name: diff_stats(diff, pos) for name, pos in reg.items()},
                                       "cut_diff_mean": float(diff[cut].mean()) if k else None}
                if k:
                    rng = rc.stable_rng(f"r2exp2|{args.task}|{args.model_key}|{shard}|{idx}")
                    post_changed = [p for p in reg["post_span_context"] if diff[p] > EPS]
                    pools = {
                        "changed_enlarged": sorted(set(span) | set(post_changed)),
                        "changed_post": post_changed,
                        "changed_near": post_changed[:args.near_window],
                    }
                    old = [p for p in reg["pre_span_context"] if p not in span and diff[p] <= EPS]
                    nulls = {name: null_draws(model, L, ec, es, ch, sh, pool, k, tgt, clean_p, scrub_p, harm,
                                              args.n_null, rng) for name, pool in pools.items()}
                    nulls["old_control"] = null_draws(model, L, ec, es, ch, sh, old, k, tgt, clean_p, scrub_p, harm,
                                                      args.n_null_old, rng)
                    for name, pool in pools.items():
                        nulls[name]["pool_mean_diff"] = float(diff[pool].mean()) if pool else None
                    nulls["old_control"]["pool_mean_diff"] = float(diff[old].mean()) if old else None
                    rec["nulls"] = nulls
                rec["seconds"] = round(time.time() - t0, 1)
                rc.jsonl_append(dst, rec)
                nl = rec.get("nulls", {})
                fmt = lambda n: "-" if not nl.get(n) or nl[n]["rate"] is None else f"{nl[n]['rate']:.2f}"  # noqa: E731
                print(f"  [{nv:3d}] item {idx} k={k} pre_span_diff_max="
                      f"{rec['diff_by_region']['pre_span_context'].get('max', float('nan')):.2e} "
                      f"enl={fmt('changed_enlarged')} post={fmt('changed_post')} near={fmt('changed_near')} "
                      f"old={fmt('old_control')} ({rec['seconds']}s)", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            print(f"[r2exp2:{args.task}] {args.model_key} shard{shard}: {nv} valid -> {dst}", flush=True)
    finally:
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
