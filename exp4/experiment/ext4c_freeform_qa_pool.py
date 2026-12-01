"""This project — Extension 4c: external free-form QA with a PROPER candidate/null pool.

FIX for Ext-4b's uninformative null. Diagnosis (analysis/ext4b_null_diagnosis.md):
Ext-4b restricted BOTH the cut-search candidate set AND the permutation-null sampling pool
to the ~2.6-token gold answer span, so a size-matched random subset of a 2.6-token pool
frequently == the cut -> null qualify 0.52-0.68 (no discriminating power). That was a
design flaw, not a real-text limit.

This version enlarges the pool to: the gold-span tokens (real evidence) PLUS a set of
PRE-SPAN context tokens as genuine uncontaminated controls. Why pre-span: attention is
causal, so corrupting the span changes the residual at every position AFTER it (verified:
100-224 downstream positions move at layer L) but ZERO positions before it. Pre-span context
tokens are therefore valid negative controls — a real bottleneck must route through the span,
not through arbitrary earlier context.

  - cut search candidates = span tokens only (the neck should be inside the evidence).
  - permutation null pool   = span tokens + K pre-span control tokens (size-matched random
    subsets drawn from this LARGER pool). If the located cut is special, random subsets that
    include control tokens should rarely rescue+sever -> null drops well below cut_found.

Also reports a "control-only" sanity null: random subsets drawn ONLY from pre-span controls
(should almost never qualify; if they do, the corruption leaked).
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

import numpy as np
import pandas as pd
import torch

import custom_experiment as ce
import ext4b_freeform_qa as e4

THR = 0.8
HARM = 0.20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--shards", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--n-items", type=int, default=500)
    ap.add_argument("--max-valid", type=int, default=80)
    ap.add_argument("--layer-label", default="half")
    ap.add_argument("--n-null", type=int, default=12)
    ap.add_argument("--max-cut", type=int, default=4)
    ap.add_argument("--n-control", type=int, default=12,
                    help="# pre-span uncontaminated control tokens added to the null pool")
    ap.add_argument("--tag", default="ext4c")
    args = ap.parse_args()
    ws = Path(args.workspace).resolve()
    spec = ce.MODEL_SPECS[args.model_key]
    print(f"[ext4c] loading {spec['model_id']} ...", flush=True)
    model, tok = ce.load_model_and_tokenizer(str(spec["model_id"]))
    decoder = ce.resolve_decoder_layers(model)
    L = ce.resolve_layer_index(len(decoder), args.layer_label)
    dev = ce.model_input_device(model)
    rng = random.Random(zlib.crc32(f"{args.model_key}|ext4c".encode()) & 0xFFFFFFFF)
    pre = "Read the passage and answer the question with the exact answer span.\n\nPassage: "
    cell: Dict[str, Any] = {}
    try:
        for shard in args.shards:
            items = e4.build_items(tok, args.n_items, shard)
            print(f"[ext4c] shard {shard}: {len(items)} items", flush=True)
            recs: List[Dict[str, Any]] = []
            nv = ncorr = nseen = 0
            for it in items:
                if nv >= args.max_valid:
                    break
                nseen += 1
                post = f"\n\nQuestion: {it['q']}\nAnswer:"
                ec = e4.encode(tok, dev, pre, it["ctx"], post, it["start"], it["gold"])
                es = e4.encode(tok, dev, pre, it["corrupt"], post, it["start"], it["distr"])
                if ec is None or es is None or ec.prompt_len != es.prompt_len or ec.evidence_positions != es.evidence_positions:
                    continue
                tgt = it["gold_ft"]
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
                # uncontaminated controls = pre-span context tokens (verified diff~0 before span).
                # restrict to context region (>= pre_len) to avoid patching the instruction prefix.
                pre_len = len(tok(pre, add_special_tokens=False)["input_ids"])
                control_candidates = [p for p in range(pre_len, span_min) if p not in span]
                # sanity: confirm controls are truly uncontaminated at L (diff small)
                diff = np.linalg.norm(ch - sh, axis=1)
                control_candidates = [p for p in control_candidates if diff[p] <= 1e-3]
                n_ctrl = min(args.n_control, len(control_candidates))
                controls = rng.sample(control_candidates, n_ctrl) if n_ctrl > 0 else []
                null_pool = sorted(set(span) | set(controls))

                # ---- cut search over span (the neck must be inside the evidence) ----
                chosen, remaining, cut = [], list(span), []
                while remaining and len(chosen) < args.max_cut:
                    best, bm, bs = None, -math.inf, None
                    for pp in remaining:
                        rs, as_, ra, aa = e4.sc(model, L, ec, es, ch, sh, chosen + [pp], tgt, clean_p, scrub_p, harm)
                        mm = min(rs if pd.notna(rs) else -9, as_ if pd.notna(as_) else -9)
                        if mm > bm:
                            bm, best, bs = mm, pp, (rs, as_, ra, aa)
                    chosen.append(best); remaining.remove(best)
                    if e4.qual(*bs, tgt):
                        cut = list(chosen); break
                found = len(cut) > 0
                k = len(cut)
                null_big = null_ctrl = math.nan
                if found:
                    # null over the ENLARGED pool (span + controls)
                    if len(null_pool) >= k:
                        q = 0
                        for _ in range(args.n_null):
                            samp = rng.sample(null_pool, k)
                            rs, as_, ra, aa = e4.sc(model, L, ec, es, ch, sh, samp, tgt, clean_p, scrub_p, harm)
                            q += int(e4.qual(rs, as_, ra, aa, tgt))
                        null_big = q / args.n_null
                    # control-only sanity null (should ~never qualify)
                    if len(controls) >= k:
                        q = 0
                        for _ in range(args.n_null):
                            samp = rng.sample(controls, k)
                            rs, as_, ra, aa = e4.sc(model, L, ec, es, ch, sh, samp, tgt, clean_p, scrub_p, harm)
                            q += int(e4.qual(rs, as_, ra, aa, tgt))
                        null_ctrl = q / args.n_null
                recs.append({"shard": shard, "n_ev": len(span), "n_pool": len(null_pool),
                             "n_control": len(controls), "cut_found": found,
                             "cut_size": float(k) if found else math.nan,
                             "narrow": bool(found and k <= 2),
                             "null_enlarged": null_big, "null_control_only": null_ctrl, "harm": harm})
                if nv % 20 == 0:
                    print(f"    shard{shard} valid={nv} (seen {nseen}, clean_correct {ncorr})", flush=True)
            df = pd.DataFrame(recs)
            df.to_csv(ws / "custom_outputs" / f"{args.tag}_{args.model_key}_shard{shard}.csv", index=False)
            fnd = df[df["cut_found"]] if len(df) else df
            cell[f"shard{shard}"] = {
                "n_seen": nseen, "n_clean_correct": ncorr, "n_valid": int(len(df)),
                "cut_found_rate": float(df["cut_found"].mean()) if len(df) else math.nan,
                "narrow_rate": float(df["narrow"].mean()) if len(df) else math.nan,
                "mean_cut_size": float(fnd["cut_size"].mean()) if len(fnd) else math.nan,
                "mean_n_ev": float(df["n_ev"].mean()) if len(df) else math.nan,
                "mean_n_pool": float(df["n_pool"].mean()) if len(df) else math.nan,
                "mean_null_enlarged": float(fnd["null_enlarged"].mean()) if len(fnd) else math.nan,
                "mean_null_control_only": float(fnd["null_control_only"].mean()) if len(fnd) else math.nan,
            }
            s = cell[f"shard{shard}"]
            print(f"  [shard{shard}] valid={s['n_valid']} cut_found={s['cut_found_rate']:.2f} "
                  f"narrow={s['narrow_rate']:.2f} size={s['mean_cut_size']:.2f} pool={s['mean_n_pool']:.1f} "
                  f"null_enlarged={s['mean_null_enlarged']:.3f} null_ctrl={s['mean_null_control_only']:.3f}", flush=True)
    finally:
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    cell["model_key"] = args.model_key
    (ws / "custom_outputs" / f"{args.tag}_{args.model_key}_summary.json").write_text(json.dumps(cell, indent=2), encoding="utf-8")
    print(f"[ext4c] DONE {args.model_key}")


if __name__ == "__main__":
    main()
