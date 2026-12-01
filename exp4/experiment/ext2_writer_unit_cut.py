"""This project — E4: per-head writer-unit (head-level) minimal causal cut +
importance-vs-cut dissociation, replicated on a SECOND family.

Motivation: the cleanest result so far — top-importance heads fail
the dual test 0% of the time — was a single-model (Qwen2.5-7B) finding. This repeats the
head-level cut search + top-importance-head dual test on >=1 more family and reports
the same three rows as the original head-level table:
head-cut found fraction, top-importance-head dual-qualify rate, random-head null.

This module RECONSTRUCTS the deleted `ext2_writer_unit_cut.py` (the workspace is
gitignored, so the original code was not recoverable from git). The protocol is
rebuilt from the surviving run log (`custom_outputs/claimgrade_progress.log`,
band = late half of layers, per-head writer units, dual restore>=0.8 AND
ablate>=0.8 qualification identical to phase2) and validated to reproduce the
archived Qwen2.5-7B numbers (head-cut found ~0.70/0.93, keyhead 0.00, null 0.00)
before extending to new families.

HEAD-LEVEL WRITER UNIT (the object). The residual write of query head h at the
decision position t is  c_h = z_h @ O_h , where z_h = sum_src alpha_h[t,src] * v_src
is the per-head context vector (== the input slice o_proj reads for head h) and
O_h = o_proj.weight[:, h*d_head:(h+1)*d_head].T . We patch a head by replacing its
o_proj INPUT slice at position t with the slice from a source run. This swaps EXACTLY
that head's writer contribution and is GQA-correct (o_proj input is per-QUERY-head;
GQA expansion already happened upstream). Cross-family faithful: Qwen2.5/Qwen3/Llama
(pre-norm), Gemma2 (sandwich) all expose self_attn.o_proj with input dim
n_q_heads*d_head, so head-slicing is norm-geometry-agnostic (o_proj input is the same
per-head context object regardless of where norms sit).

DUAL CUT (same criterion as phase2, units = heads not positions):
  restore: patch cut-heads' writer at t on the SCRUBBED prompt with CLEAN values;
           restore_score = normalized_delta(restored_correct - scrub_prob, harm)
  ablate : patch cut-heads' writer at t on the CLEAN prompt with SCRUBBED values;
           ablate_score  = normalized_delta(clean_prob - ablated_correct, harm)
  qualifies iff restore>=0.8 AND ablate>=0.8 AND restored_arg==correct AND ablated_arg!=correct.

IMPORTANCE (the "heatmap" a practitioner reads, computed offline / free): direct
logit attribution of head h to the decision margin,
  imp_h = c_h_clean . (W_U[correct] - W_U[alt_clean]) ,
i.e. how much head h's clean write pushes the correct label over the best competitor.
Heads are ranked by imp_h descending. The greedy cut search is restricted to the
top-K heads by this importance (giving importance its BEST shot — a conservative test
for the "importance != cut" claim). The top-importance-head comparison takes the top-k
imp_h heads (same size k as the found cut) and asks whether THAT set dual-qualifies.
The random-head null draws size-k random head sets from the band.

Honest scope: head-cut EXISTENCE is expected to be model-dependent (wide GQA heads /
head_dim differ across families); the robust, portable half of the thesis is the
importance != cut dissociation WHERE a head-cut exists. We report both and never
relabel a head-cut-existence null as support.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

import custom_experiment as ce


# ----------------------------- head geometry -----------------------------

@dataclass
class HeadGeom:
    n_layers: int
    n_q_heads: int
    d_head: int
    band: List[int]  # layer indices searched


def infer_head_geometry(model, band_frac_lo: float = 0.5, band_frac_hi: float = 1.0) -> HeadGeom:
    layers = ce.resolve_decoder_layers(model)
    n_layers = len(layers)
    attn = layers[0].self_attn
    cfg = model.config
    n_q = int(getattr(cfg, "num_attention_heads"))
    o_in = int(attn.o_proj.in_features)
    d_head = o_in // n_q
    lo = max(1, int(math.floor(band_frac_lo * n_layers)))
    hi = min(n_layers, int(math.ceil(band_frac_hi * n_layers)))
    band = list(range(lo, hi))
    return HeadGeom(n_layers=n_layers, n_q_heads=n_q, d_head=d_head, band=band)


# ----------------------------- capture o_proj inputs -----------------------------

def capture_oproj_inputs_and_probs(
    *, model, encoded: ce.EncodedPrompt, label_token_ids: Dict[str, int], band: Sequence[int],
) -> Tuple[Dict[str, float], Dict[int, torch.Tensor]]:
    """Run once; return restricted label probs AND, per band-layer, the o_proj INPUT
    row at the decision position t=prompt_len-1 (the concatenated per-head context)."""
    layers = ce.resolve_decoder_layers(model)
    t = encoded.prompt_len - 1
    store: Dict[int, torch.Tensor] = {}
    handles = []
    for L in band:
        oproj = layers[L].self_attn.o_proj

        def make_hook(layer_idx: int):
            def pre_hook(module, args):
                x = args[0]
                if torch.is_tensor(x) and x.ndim == 3 and int(x.shape[1]) == encoded.prompt_len:
                    store[layer_idx] = x[0, t, :].detach().float().cpu().clone()
                return None
            return pre_hook

        handles.append(oproj.register_forward_pre_hook(make_hook(L)))
    try:
        with torch.no_grad():
            out = model(
                input_ids=encoded.input_ids,
                attention_mask=encoded.attention_mask,
                position_ids=encoded.position_ids,
                use_cache=False,
                return_dict=True,
            )
    finally:
        for h in handles:
            h.remove()
    logits = out.logits[0, t].float().detach()
    probs = ce.restricted_probs(logits, label_token_ids, ce.LABELS)
    return probs, store


# ----------------------------- head-level patching -----------------------------

def patch_heads_probs(
    *, model, encoded_target: ce.EncodedPrompt, label_token_ids: Dict[str, int],
    heads: Sequence[Tuple[int, int]], source_oproj: Dict[int, torch.Tensor], d_head: int,
) -> Dict[str, float]:
    """Patch, at t=prompt_len-1, the o_proj input slice of each (layer, q_head) in
    `heads` with the corresponding slice from `source_oproj` (captured on the source
    prompt). Swaps exactly those heads' writer contributions."""
    layers = ce.resolve_decoder_layers(model)
    device = ce.model_input_device(model)
    t = encoded_target.prompt_len - 1
    by_layer: Dict[int, List[int]] = {}
    for (L, h) in heads:
        by_layer.setdefault(L, []).append(h)
    handles = []
    state: Dict[int, bool] = {}
    for L, hs in by_layer.items():
        oproj = layers[L].self_attn.o_proj
        src_row = source_oproj[L].to(device=device)

        def make_hook(layer_idx: int, head_list: List[int], src: torch.Tensor):
            def pre_hook(module, args):
                if state.get(layer_idx, False):
                    return None
                x = args[0]
                if not (torch.is_tensor(x) and x.ndim == 3 and int(x.shape[1]) == encoded_target.prompt_len):
                    return None
                x = x.clone()
                for h in head_list:
                    sl = slice(h * d_head, (h + 1) * d_head)
                    x[0, t, sl] = src[sl].to(dtype=x.dtype)
                state[layer_idx] = True
                return (x, *args[1:])
            return pre_hook

        handles.append(oproj.register_forward_pre_hook(make_hook(L, hs, src_row)))
    try:
        with torch.no_grad():
            out = model(
                input_ids=encoded_target.input_ids,
                attention_mask=encoded_target.attention_mask,
                position_ids=encoded_target.position_ids,
                use_cache=False,
                return_dict=True,
            )
    finally:
        for h in handles:
            h.remove()
    logits = out.logits[0, t].float().detach()
    return ce.restricted_probs(logits, label_token_ids, ce.LABELS)


# ----------------------------- per-case bundle -----------------------------

@dataclass
class HeadBundle:
    row: Dict[str, Any]
    clean_encoded: ce.EncodedPrompt
    scrubbed_encoded: ce.EncodedPrompt
    clean_probs: Dict[str, float]
    scrubbed_probs: Dict[str, float]
    clean_argmax: str
    scrubbed_argmax: str
    clean_oproj: Dict[int, torch.Tensor]
    scrubbed_oproj: Dict[int, torch.Tensor]
    importance: Dict[Tuple[int, int], float]  # head -> direct-logit-attribution to margin


def build_head_bundle(
    *, model, tokenizer, label_token_ids, row, geom: HeadGeom, unembed: torch.Tensor,
) -> HeadBundle:
    device = ce.model_input_device(model)
    clean_encoded = ce.encode_prompt(tokenizer, device, ce.render_segments(row, scrubbed=False))
    scrubbed_encoded = ce.encode_prompt(tokenizer, device, ce.render_segments(row, scrubbed=True))
    for g in ce.GROUP_ORDER:
        if len(clean_encoded.group_positions[g]) != len(scrubbed_encoded.group_positions[g]):
            raise RuntimeError(f"Group tokenization mismatch prompt_id={row['prompt_id']} group={g}")
    clean_probs, clean_oproj = capture_oproj_inputs_and_probs(
        model=model, encoded=clean_encoded, label_token_ids=label_token_ids, band=geom.band)
    scrubbed_probs, scrubbed_oproj = capture_oproj_inputs_and_probs(
        model=model, encoded=scrubbed_encoded, label_token_ids=label_token_ids, band=geom.band)
    clean_argmax = max(clean_probs.items(), key=lambda kv: (kv[1], kv[0]))[0]
    scrubbed_argmax = max(scrubbed_probs.items(), key=lambda kv: (kv[1], kv[0]))[0]

    # Importance = direct logit attribution of each head's CLEAN write to the decision
    # margin (correct vs best competitor). Offline, no extra forward passes.
    correct_label = str(row["correct_label"])
    alt_label = max((v for k, v in clean_probs.items() if k != correct_label), default=0.0)
    alt_name = max(((k, v) for k, v in clean_probs.items() if k != correct_label),
                   key=lambda kv: kv[1], default=(correct_label, 0.0))[0]
    u = (unembed[label_token_ids[correct_label]] - unembed[label_token_ids[alt_name]]).float()  # [d_model]
    importance: Dict[Tuple[int, int], float] = {}
    for L in geom.band:
        oproj_w = ce.resolve_decoder_layers(model)[L].self_attn.o_proj.weight.detach().float().cpu()  # [d_model, n_q*d_head]
        z = clean_oproj[L]  # [n_q*d_head]
        for h in range(geom.n_q_heads):
            sl = slice(h * geom.d_head, (h + 1) * geom.d_head)
            O_h = oproj_w[:, sl].T  # [d_head, d_model]
            c_h = z[sl] @ O_h  # [d_model]
            importance[(L, h)] = float(c_h @ u)
    return HeadBundle(
        row=row, clean_encoded=clean_encoded, scrubbed_encoded=scrubbed_encoded,
        clean_probs=clean_probs, scrubbed_probs=scrubbed_probs,
        clean_argmax=clean_argmax, scrubbed_argmax=scrubbed_argmax,
        clean_oproj=clean_oproj, scrubbed_oproj=scrubbed_oproj, importance=importance,
    )


# ----------------------------- scoring -----------------------------

def dual_scores(
    *, model, label_token_ids, bundle: HeadBundle, heads: Sequence[Tuple[int, int]], d_head: int,
    correct_label: str, clean_prob: float, scrub_prob: float, harm: float,
) -> Tuple[float, float, str, str]:
    restored = patch_heads_probs(
        model=model, encoded_target=bundle.scrubbed_encoded, label_token_ids=label_token_ids,
        heads=heads, source_oproj=bundle.clean_oproj, d_head=d_head)
    ablated = patch_heads_probs(
        model=model, encoded_target=bundle.clean_encoded, label_token_ids=label_token_ids,
        heads=heads, source_oproj=bundle.scrubbed_oproj, d_head=d_head)
    r_arg = max(restored.items(), key=lambda kv: (kv[1], kv[0]))[0]
    a_arg = max(ablated.items(), key=lambda kv: (kv[1], kv[0]))[0]
    rs = ce.normalized_delta(float(restored[correct_label]) - scrub_prob, harm)
    as_ = ce.normalized_delta(clean_prob - float(ablated[correct_label]), harm)
    return rs, as_, r_arg, a_arg


def qualifies(rs, as_, r_arg, a_arg, correct_label, thr=0.8) -> bool:
    return bool(pd.notna(rs) and pd.notna(as_) and rs >= thr and as_ >= thr
                and r_arg == correct_label and a_arg != correct_label)


def greedy_head_cut(
    *, model, label_token_ids, bundle: HeadBundle, pool: List[Tuple[int, int]], d_head: int,
    correct_label, clean_prob, scrub_prob, harm, thr=0.8, max_cut=6,
) -> Tuple[List[Tuple[int, int]], float, float]:
    chosen: List[Tuple[int, int]] = []
    remaining = list(pool)
    while remaining and len(chosen) < max_cut:
        best_head, best_min, best = None, -math.inf, None
        for hd in remaining:
            trial = chosen + [hd]
            rs, as_, ra, aa = dual_scores(
                model=model, label_token_ids=label_token_ids, bundle=bundle, heads=trial,
                d_head=d_head, correct_label=correct_label, clean_prob=clean_prob,
                scrub_prob=scrub_prob, harm=harm)
            m = min(rs if pd.notna(rs) else -9, as_ if pd.notna(as_) else -9)
            if m > best_min:
                best_min, best_head, best = m, hd, (rs, as_, ra, aa)
        chosen.append(best_head)
        remaining.remove(best_head)
        rs, as_, ra, aa = best
        if qualifies(rs, as_, ra, aa, correct_label, thr):
            return chosen, float(rs), float(as_)
    return [], math.nan, math.nan


def keyhead_topk_qualifies(
    *, model, label_token_ids, bundle: HeadBundle, k: int, d_head: int,
    correct_label, clean_prob, scrub_prob, harm, thr=0.8,
) -> bool:
    ranked = sorted(bundle.importance.items(), key=lambda kv: kv[1], reverse=True)
    topk = [h for h, _ in ranked[:k]]
    rs, as_, ra, aa = dual_scores(
        model=model, label_token_ids=label_token_ids, bundle=bundle, heads=topk, d_head=d_head,
        correct_label=correct_label, clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm)
    return qualifies(rs, as_, ra, aa, correct_label, thr)


def random_head_null(
    *, model, label_token_ids, bundle: HeadBundle, k: int, band_heads: List[Tuple[int, int]], d_head: int,
    correct_label, clean_prob, scrub_prob, harm, n_samples: int, rng: random.Random, thr=0.8,
) -> float:
    if len(band_heads) < k or k == 0:
        return math.nan
    qual = 0
    for _ in range(n_samples):
        sample = rng.sample(band_heads, k)
        rs, as_, ra, aa = dual_scores(
            model=model, label_token_ids=label_token_ids, bundle=bundle, heads=sample, d_head=d_head,
            correct_label=correct_label, clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm)
        if qualifies(rs, as_, ra, aa, correct_label, thr):
            qual += 1
    return qual / n_samples


# ----------------------------- per-case driver -----------------------------

def evaluate_case(
    *, model, label_token_ids, bundle: HeadBundle, geom: HeadGeom, top_k_pool: int, max_cut: int,
    n_null: int, rng: random.Random, harm_threshold=0.20, thr=0.8,
) -> Dict[str, Any]:
    row = bundle.row
    correct_label = str(row["correct_label"])
    clean_prob = float(bundle.clean_probs[correct_label])
    scrub_prob = float(bundle.scrubbed_probs[correct_label])
    harm = clean_prob - scrub_prob
    valid = bool(bundle.clean_argmax == correct_label and harm >= harm_threshold)
    band_heads = [(L, h) for L in geom.band for h in range(geom.n_q_heads)]
    rec: Dict[str, Any] = {
        "prompt_id": str(row["prompt_id"]), "prompt_family": str(row["prompt_family"]),
        "lexical_pack": str(row["lexical_pack"]), "example_rank": int(row["example_rank"]),
        "correct_label": correct_label, "harm": harm, "valid_case": valid,
        "clean_correct": bool(bundle.clean_argmax == correct_label),
        "n_band_heads": len(band_heads),
    }
    if not valid:
        rec.update({"head_cut_found": False, "head_cut_size": math.nan, "narrow_cut_case": False,
                    "restore_score": math.nan, "ablate_score": math.nan,
                    "keyhead_topk_qualify": math.nan, "random_head_null": math.nan,
                    "head_cut_json": "[]"})
        return rec
    # greedy pool: top-K heads by importance (gives importance its best shot; bounds cost)
    ranked = sorted(bundle.importance.items(), key=lambda kv: kv[1], reverse=True)
    pool = [h for h, _ in ranked[:top_k_pool]]
    cut, rs, as_ = greedy_head_cut(
        model=model, label_token_ids=label_token_ids, bundle=bundle, pool=pool, d_head=geom.d_head,
        correct_label=correct_label, clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm,
        thr=thr, max_cut=max_cut)
    found = len(cut) > 0
    k = len(cut)
    keyhead_q = math.nan
    null_rate = math.nan
    if found:
        keyhead_q = float(keyhead_topk_qualifies(
            model=model, label_token_ids=label_token_ids, bundle=bundle, k=k, d_head=geom.d_head,
            correct_label=correct_label, clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm, thr=thr))
        null_rate = random_head_null(
            model=model, label_token_ids=label_token_ids, bundle=bundle, k=k, band_heads=band_heads,
            d_head=geom.d_head, correct_label=correct_label, clean_prob=clean_prob,
            scrub_prob=scrub_prob, harm=harm, n_samples=n_null, rng=rng, thr=thr)
    rec.update({
        "head_cut_found": found,
        "head_cut_size": float(k) if found else math.nan,
        "narrow_cut_case": bool(found and k <= 2),
        "restore_score": float(rs) if found else math.nan,
        "ablate_score": float(as_) if found else math.nan,
        "keyhead_topk_qualify": keyhead_q,
        "random_head_null": null_rate,
        "head_cut_json": json.dumps(cut),
    })
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--pack", default="pack_a")
    ap.add_argument("--families", nargs="+", default=["mode_pick", "route_pick", "tool_mode_pick"])
    ap.add_argument("--max-examples", type=int, default=50)
    ap.add_argument("--max-valid", type=int, default=30)
    ap.add_argument("--n-null", type=int, default=8)
    ap.add_argument("--max-cut", type=int, default=6)
    ap.add_argument("--top-k-pool", type=int, default=40,
                    help="greedy searches within the top-K heads by importance")
    ap.add_argument("--tag", default="ext2")
    args = ap.parse_args()

    workspace = Path(args.workspace).resolve()
    rows_all = ce.jsonl_load(workspace / "prompts.jsonl")
    ranks = set(range(1, args.max_examples + 1))
    fams = set(args.families)
    spec = ce.MODEL_SPECS[args.model_key]
    print(f"[ext2] loading {spec['model_id']} ...", flush=True)
    model, tokenizer = ce.load_model_and_tokenizer(str(spec["model_id"]))
    label_token_ids = ce.resolve_single_token_ids(tokenizer, ce.LABELS)
    unembed = model.get_output_embeddings().weight.detach().float().cpu()
    geom = infer_head_geometry(model)
    print(f"[ext2] layers={geom.n_layers} band={geom.band[0]}..{geom.band[-1]} "
          f"n_heads={geom.n_q_heads} head_dim={geom.d_head}", flush=True)

    rng = random.Random(zlib.crc32(f"{args.model_key}|{args.pack}".encode()) & 0xFFFFFFFF)
    rows = [r for r in rows_all
            if int(r["example_rank"]) in ranks and str(r["lexical_pack"]) == args.pack
            and str(r["prompt_family"]) in fams]
    records: List[Dict[str, Any]] = []
    n_valid = 0
    try:
        for i, row in enumerate(rows):
            bundle = build_head_bundle(
                model=model, tokenizer=tokenizer, label_token_ids=label_token_ids,
                row=row, geom=geom, unembed=unembed)
            correct = str(row["correct_label"])
            harm = float(bundle.clean_probs[correct]) - float(bundle.scrubbed_probs[correct])
            pre_valid = bundle.clean_argmax == correct and harm >= 0.20
            if pre_valid and n_valid >= args.max_valid:
                continue
            rec = evaluate_case(
                model=model, label_token_ids=label_token_ids, bundle=bundle, geom=geom,
                top_k_pool=args.top_k_pool, max_cut=args.max_cut, n_null=args.n_null, rng=rng)
            if rec["valid_case"]:
                n_valid += 1
                kf = "T" if rec["head_cut_found"] else "F"
                print(f"    [{n_valid}] {rec['prompt_family']}: cut_found={rec['head_cut_found']} "
                      f"k={0 if not rec['head_cut_found'] else int(rec['head_cut_size'])} "
                      f"keyhead_topk_qual={rec['keyhead_topk_qualify']} null={rec['random_head_null']}",
                      flush=True)
            rec["model_key"] = args.model_key
            rec["parameter_scale"] = spec["parameter_scale"]
            rec["model_family"] = spec["model_family"]
            records.append(rec)
            if n_valid >= args.max_valid:
                break
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(records)
    out_csv = workspace / "custom_outputs" / f"{args.tag}_{args.model_key}_{args.pack}_cases.csv"
    df.to_csv(out_csv, index=False)
    valid = df[df["valid_case"]]
    found = valid[valid["head_cut_found"] == True]
    summary = {
        "model_key": args.model_key, "model_family": spec["model_family"],
        "parameter_scale": spec["parameter_scale"], "pack": args.pack,
        "band_lo": geom.band[0], "band_hi": geom.band[-1], "n_heads": geom.n_q_heads,
        "head_dim": geom.d_head, "n_cases": int(len(df)), "n_valid": int(len(valid)),
        "clean_accuracy": float(df["clean_correct"].mean()) if len(df) else math.nan,
        "head_cut_found_rate": float(valid["head_cut_found"].mean()) if len(valid) else math.nan,
        "mean_head_cut_size": float(found["head_cut_size"].mean()) if len(found) else math.nan,
        "narrow_rate": float(valid["narrow_cut_case"].mean()) if len(valid) else math.nan,
        "keyhead_topk_qualify_rate": float(found["keyhead_topk_qualify"].mean()) if len(found) else math.nan,
        "random_head_null_rate": float(found["random_head_null"].mean()) if len(found) else math.nan,
        "n_found": int(len(found)),
    }
    out_json = workspace / "custom_outputs" / f"{args.tag}_{args.model_key}_{args.pack}_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== EXT2 writer-unit (head) cut: {args.model_key}/{args.pack} (n_valid={summary['n_valid']}) ===")
    print(f"  head_cut_found={summary['head_cut_found_rate']:.2f} "
          f"mean_head_cut_size={summary['mean_head_cut_size']:.2f} narrow={summary['narrow_rate']:.2f}")
    print(f"  SHARPER-THAN-KEYHEAD: same-size top-k key-head set qualifies "
          f"{summary['keyhead_topk_qualify_rate']:.2f} | random-head null {summary['random_head_null_rate']:.3f}")
    print(f"  (cut sharper than key-head iff cut_found >> keyhead_topk_qualify_rate, and >> null)")
    print(f"[ok  ] {out_json}")


if __name__ == "__main__":
    main()
