"""This project -- E4: head-level dissociation replication on a second family.

Closes: "your cleanest result -- top-importance heads fail the dual test 0% of the time --
is a single-model (Qwen2.5-7B) finding" (experiment_plan.md, Tier 2, E4).

IMPORTANT PROVENANCE NOTE: the script that produced the paper's Table 3
(custom_outputs/site_audit_headcut_qwen_7b_summary.json, cited in
paper/sections/06_appendix.tex) and the writer-decomposition module it depended on
(src/decompose_attention.py, referenced in analysis/repair_plan.md) are NOT present in
this shared repo -- only their output numbers survive, in the paper text. This module is a
from-scratch RE-IMPLEMENTATION of the described method, not a rerun of the original code.
Before trusting it on a second family, run it on Qwen2.5-7B first and compare against the
paper's own Table 3 (cut-found 0.61, top-importance-heads 0.00, random-heads 0.00) -- see
run_e4.sh.

METHOD (reconstructed from paper/sections/03_methods.tex, 04_results.tex, 06_appendix.tex
and analysis/repair_plan.md's description of the missing script):
  - Candidate units: individual attention heads (layer, head) in the LATE-LAYER BAND (last
    quartile of the network) -- appendix: "the finer layer band for the per-head Table 3
    contrast is the Qwen2.5-7B late-layer band (last quartile of layers)".
  - Position: the answer/decision position (prompt_len - 1), the same position every other
    script in this repo reads the next-token distribution from.
  - Patching a head's contribution: standard multi-head attention concatenates each head's
    context vector and passes the result through ONE linear layer, o_proj. Because o_proj is
    linear, o_proj(concat(head_0..head_H)) = sum_h o_proj_slice_h(head_h) -- so replacing one
    head's PRE-o_proj context vector with a different run's value, then letting o_proj do its
    normal matmul, is mathematically identical to "only that head's write to the residual
    stream changed, every other head's write is untouched." Implemented as a forward
    pre-hook on self_attn.o_proj (same clone-and-slice pattern as
    ext4b_freeform_qa.patch / phase2_finer_cut.patch_positions_probs, just slicing the head
    dimension of o_proj's INPUT instead of the position dimension of a layer's hidden state).
  - head_dim is derived from o_proj.in_features // num_attention_heads (the actual weight
    matrix shape), NOT from hidden_size // num_attention_heads -- Gemma2 uses a custom
    head_dim that doesn't divide evenly that way, so trusting the shape avoids a silent
    dimension bug on that family.
  - Same dual qualification as every other object in this repo: restore_score >= thr AND
    ablate_score >= thr (thr=0.8), normalized by harm.
  - Three rows to match Table 3 exactly: (1) cut-found rate of a greedy head-level search;
    (2) does the same-size set of highest single-head-importance heads pass the dual test;
    (3) does a same-size random set of heads pass the dual test.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

import custom_experiment as ce

THR = 0.8
HARM_THRESHOLD = 0.20


def late_quartile_layers(num_layers: int) -> List[int]:
    start = int(math.floor(0.75 * num_layers))
    return list(range(max(1, start), num_layers))


def head_geometry(model) -> Tuple[int, int]:
    """(num_heads, head_dim), with head_dim derived from the ACTUAL o_proj weight shape
    rather than hidden_size // num_heads (wrong for Gemma2's custom head_dim)."""
    decoder_layers = ce.resolve_decoder_layers(model)
    num_heads = int(model.config.num_attention_heads)
    o_proj = decoder_layers[0].self_attn.o_proj
    in_features = int(o_proj.in_features)
    if in_features % num_heads != 0:
        raise RuntimeError(f"o_proj.in_features={in_features} not divisible by num_heads={num_heads}")
    return num_heads, in_features // num_heads


# ----------------------------- capture (clean + scrubbed head vectors) -----------------------------

def capture_case(*, model, tokenizer, label_token_ids, row, layer_indices: Sequence[int],
                 num_heads: int, head_dim: int):
    device = ce.model_input_device(model)
    clean_encoded = ce.encode_prompt(tokenizer, device, ce.render_segments(row, scrubbed=False))
    scrubbed_encoded = ce.encode_prompt(tokenizer, device, ce.render_segments(row, scrubbed=True))

    def run_and_capture(encoded: ce.EncodedPrompt):
        decoder_layers = ce.resolve_decoder_layers(model)
        captured: Dict[int, torch.Tensor] = {}
        pos = encoded.prompt_len - 1
        handles = []

        def make_hook(layer_idx):
            def pre_hook(module, args, kwargs):
                x = args[0] if args else kwargs.get("input")
                captured[layer_idx] = x[0, pos, :].detach().float().cpu().clone()
                return None
            return pre_hook

        for li in layer_indices:
            o_proj = decoder_layers[li].self_attn.o_proj
            handles.append(o_proj.register_forward_pre_hook(make_hook(li), with_kwargs=True))
        try:
            with torch.no_grad():
                out = model(input_ids=encoded.input_ids, attention_mask=encoded.attention_mask,
                            position_ids=encoded.position_ids, use_cache=False, return_dict=True)
        finally:
            for h in handles:
                h.remove()
        logits = out.logits[0, pos].float().detach()
        probs = ce.restricted_probs(logits, label_token_ids, ce.LABELS)
        head_vecs = {li: captured[li].view(num_heads, head_dim) for li in layer_indices}
        return probs, head_vecs

    clean_probs, clean_heads = run_and_capture(clean_encoded)
    scrub_probs, scrub_heads = run_and_capture(scrubbed_encoded)
    clean_argmax = max(clean_probs.items(), key=lambda kv: (kv[1], kv[0]))[0]
    scrub_argmax = max(scrub_probs.items(), key=lambda kv: (kv[1], kv[0]))[0]
    return {
        "clean_encoded": clean_encoded, "scrubbed_encoded": scrubbed_encoded,
        "clean_probs": clean_probs, "scrubbed_probs": scrub_probs,
        "clean_argmax": clean_argmax, "scrubbed_argmax": scrub_argmax,
        "clean_heads": clean_heads, "scrubbed_heads": scrub_heads,
    }


# ----------------------------- per-head patch + dual score -----------------------------

def patch_heads_probs(*, model, label_token_ids, target_encoded: ce.EncodedPrompt,
                      layer_head_map: Dict[int, List[int]],
                      source_heads: Dict[int, torch.Tensor]) -> Dict[str, float]:
    decoder_layers = ce.resolve_decoder_layers(model)
    device = ce.model_input_device(model)
    pos = target_encoded.prompt_len - 1
    handles = []

    def make_hook(heads_to_patch, src):
        def pre_hook(module, args, kwargs):
            x = args[0] if args else kwargs.get("input")
            x = x.clone()
            shape = x.shape[-1]
            xp = x[0, pos, :].view(src.shape[0], src.shape[1]).clone()
            for h in heads_to_patch:
                xp[h] = src[h].to(dtype=xp.dtype, device=device)
            x[0, pos, :] = xp.view(shape)
            if args:
                return (x, *args[1:]), kwargs
            kwargs = dict(kwargs)
            kwargs["input"] = x
            return args, kwargs
        return pre_hook

    for li, heads in layer_head_map.items():
        o_proj = decoder_layers[li].self_attn.o_proj
        handles.append(o_proj.register_forward_pre_hook(make_hook(heads, source_heads[li]), with_kwargs=True))
    try:
        with torch.no_grad():
            out = model(input_ids=target_encoded.input_ids, attention_mask=target_encoded.attention_mask,
                        position_ids=target_encoded.position_ids, use_cache=False, return_dict=True)
    finally:
        for h in handles:
            h.remove()
    logits = out.logits[0, pos].float().detach()
    return ce.restricted_probs(logits, label_token_ids, ce.LABELS)


def joint_scores_for_heads(*, model, label_token_ids, bundle, candidate: List[Tuple[int, int]],
                           correct_label: str, clean_prob: float, scrub_prob: float, harm: float
                           ) -> Tuple[float, float, str, str]:
    layer_head_map: Dict[int, List[int]] = {}
    for li, h in candidate:
        layer_head_map.setdefault(li, []).append(h)
    restored = patch_heads_probs(model=model, label_token_ids=label_token_ids,
                                 target_encoded=bundle["scrubbed_encoded"], layer_head_map=layer_head_map,
                                 source_heads=bundle["clean_heads"])
    ablated = patch_heads_probs(model=model, label_token_ids=label_token_ids,
                                target_encoded=bundle["clean_encoded"], layer_head_map=layer_head_map,
                                source_heads=bundle["scrubbed_heads"])
    r_arg = max(restored.items(), key=lambda kv: (kv[1], kv[0]))[0]
    a_arg = max(ablated.items(), key=lambda kv: (kv[1], kv[0]))[0]
    restore_score = ce.normalized_delta(float(restored[correct_label]) - scrub_prob, harm)
    ablate_score = ce.normalized_delta(clean_prob - float(ablated[correct_label]), harm)
    return restore_score, ablate_score, r_arg, a_arg


def qualifies(rs, as_, ra, aa, correct_label, thr=THR) -> bool:
    return bool(pd.notna(rs) and pd.notna(as_) and rs >= thr and as_ >= thr
               and ra == correct_label and aa != correct_label)


# ----------------------------- greedy search + baselines -----------------------------

def greedy_head_cut(*, model, label_token_ids, bundle, candidates: List[Tuple[int, int]],
                    correct_label, clean_prob, scrub_prob, harm, max_size: Optional[int] = None
                    ) -> Tuple[List[Tuple[int, int]], float, float]:
    if max_size is None:
        max_size = len(candidates)
    chosen: List[Tuple[int, int]] = []
    remaining = list(candidates)
    while remaining and len(chosen) < max_size:
        best, best_min, best_scores = None, -math.inf, None
        for cand in remaining:
            trial = chosen + [cand]
            rs, as_, ra, aa = joint_scores_for_heads(model=model, label_token_ids=label_token_ids,
                                                     bundle=bundle, candidate=trial, correct_label=correct_label,
                                                     clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm)
            m = min(rs if pd.notna(rs) else -9, as_ if pd.notna(as_) else -9)
            if m > best_min:
                best_min, best, best_scores = m, cand, (rs, as_, ra, aa)
        chosen.append(best)
        remaining.remove(best)
        rs, as_, ra, aa = best_scores
        if qualifies(rs, as_, ra, aa, correct_label):
            return chosen, float(rs), float(as_)
    return [], math.nan, math.nan


def single_head_importance(*, model, label_token_ids, bundle, candidates, correct_label,
                           clean_prob, scrub_prob, harm) -> Dict[Tuple[int, int], float]:
    imp = {}
    for cand in candidates:
        rs, as_, ra, aa = joint_scores_for_heads(model=model, label_token_ids=label_token_ids, bundle=bundle,
                                                 candidate=[cand], correct_label=correct_label,
                                                 clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm)
        imp[cand] = min(rs if pd.notna(rs) else -9.0, as_ if pd.notna(as_) else -9.0)
    return imp


def topk_importance_qualifies(*, model, label_token_ids, bundle, ranked, k, correct_label,
                              clean_prob, scrub_prob, harm) -> Optional[bool]:
    topk = ranked[:k]
    if len(topk) < k:
        return None
    rs, as_, ra, aa = joint_scores_for_heads(model=model, label_token_ids=label_token_ids, bundle=bundle,
                                             candidate=topk, correct_label=correct_label,
                                             clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm)
    return bool(qualifies(rs, as_, ra, aa, correct_label))


def random_heads_qualify_rate(*, model, label_token_ids, bundle, candidates, k, exclude, correct_label,
                              clean_prob, scrub_prob, harm, n_samples, rng) -> float:
    pool = list(candidates)
    if len(pool) < k or k == 0:
        return math.nan
    exclude_set = set(exclude)
    qual = 0
    for _ in range(n_samples):
        sample = rng.sample(pool, k)
        if set(sample) == exclude_set:
            sample = rng.sample(pool, k)
        rs, as_, ra, aa = joint_scores_for_heads(model=model, label_token_ids=label_token_ids, bundle=bundle,
                                                 candidate=sample, correct_label=correct_label,
                                                 clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm)
        qual += int(qualifies(rs, as_, ra, aa, correct_label))
    return qual / n_samples


# ----------------------------- per-case driver -----------------------------

def evaluate_case(*, model, tokenizer, label_token_ids, row, layer_indices, num_heads, head_dim, n_null, rng,
                  max_size: Optional[int] = None) -> Dict[str, Any]:
    correct_label = str(row["correct_label"])
    bundle = capture_case(model=model, tokenizer=tokenizer, label_token_ids=label_token_ids, row=row,
                          layer_indices=layer_indices, num_heads=num_heads, head_dim=head_dim)
    clean_prob = float(bundle["clean_probs"][correct_label])
    scrub_prob = float(bundle["scrubbed_probs"][correct_label])
    harm = clean_prob - scrub_prob
    valid = bool(bundle["clean_argmax"] == correct_label and harm >= HARM_THRESHOLD)
    rec: Dict[str, Any] = {"prompt_id": str(row["prompt_id"]), "prompt_family": str(row["prompt_family"]),
                           "lexical_pack": str(row["lexical_pack"]), "correct_label": correct_label,
                           "clean_correct": bool(bundle["clean_argmax"] == correct_label), "harm": harm,
                           "valid_case": valid}
    if not valid:
        rec.update({"cut_found": False, "cut_size": math.nan, "topk_importance_qualifies": None,
                   "random_qualify_rate": math.nan})
        return rec

    candidates = [(li, h) for li in layer_indices for h in range(num_heads)]
    cut, rs, as_ = greedy_head_cut(model=model, label_token_ids=label_token_ids, bundle=bundle,
                                   candidates=candidates, correct_label=correct_label,
                                   clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm, max_size=max_size)
    found = len(cut) > 0
    k = len(cut)
    rec.update({"cut_found": found, "cut_size": float(k) if found else math.nan,
               "cut_heads_json": json.dumps(cut) if found else "[]"})
    if not found:
        rec.update({"topk_importance_qualifies": None, "random_qualify_rate": math.nan})
        return rec

    imp = single_head_importance(model=model, label_token_ids=label_token_ids, bundle=bundle,
                                 candidates=candidates, correct_label=correct_label,
                                 clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm)
    ranked = [c for c, _ in sorted(imp.items(), key=lambda kv: kv[1], reverse=True)]
    topk_q = topk_importance_qualifies(model=model, label_token_ids=label_token_ids, bundle=bundle,
                                       ranked=ranked, k=k, correct_label=correct_label,
                                       clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm)
    rand_rate = random_heads_qualify_rate(model=model, label_token_ids=label_token_ids, bundle=bundle,
                                          candidates=candidates, k=k, exclude=cut, correct_label=correct_label,
                                          clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm,
                                          n_samples=n_null, rng=rng)
    rec.update({"topk_importance_qualifies": topk_q, "random_qualify_rate": rand_rate})
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--packs", nargs="+", default=["pack_a"])
    ap.add_argument("--max-examples", type=int, default=60)
    ap.add_argument("--max-valid-per-cell", type=int, default=30,
                    help="head-level search has a much bigger candidate pool than the "
                         "position-level cut, so keep this modest to bound runtime.")
    ap.add_argument("--n-null", type=int, default=20)
    ap.add_argument("--max-cut-size", type=int, default=6)
    ap.add_argument("--tag", default="e4head")
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    rows_all = ce.jsonl_load(ws / "prompts.jsonl")
    ranks = set(range(1, args.max_examples + 1))
    spec = ce.MODEL_SPECS[args.model_key]
    print(f"[e4head] loading {spec['model_id']} ...", flush=True)
    model, tokenizer = ce.load_model_and_tokenizer(str(spec["model_id"]))
    num_layers = len(ce.resolve_decoder_layers(model))
    layer_indices = late_quartile_layers(num_layers)
    num_heads, head_dim = head_geometry(model)
    print(f"[e4head] num_layers={num_layers} late-quartile layers={layer_indices} "
          f"num_heads={num_heads} head_dim={head_dim} candidates={len(layer_indices) * num_heads}", flush=True)
    label_token_ids = ce.resolve_single_token_ids(tokenizer, ce.LABELS)

    cell: Dict[str, Any] = {"model_key": args.model_key, "model_family": spec["model_family"],
                            "parameter_scale": spec["parameter_scale"], "num_layers": num_layers,
                            "late_quartile_layers": layer_indices, "num_heads": num_heads, "head_dim": head_dim}
    try:
        for pack in args.packs:
            rng = random.Random(zlib.crc32(f"e4head|{args.model_key}|{pack}".encode()) & 0xFFFFFFFF)
            rows = [r for r in rows_all if int(r["example_rank"]) in ranks and str(r["lexical_pack"]) == pack]
            print(f"[e4head] {args.model_key}/{pack}: {len(rows)} prompts", flush=True)
            records: List[Dict[str, Any]] = []
            n_valid = 0
            for i, row in enumerate(rows):
                bundle_probe = None
                # cheap pre-check: skip building the expensive multi-layer bundle if we've
                # already hit the cap (mirrors phase2_finer_cut.py's pattern, but here the
                # bundle IS the expensive part, so we do a fast validity pre-check first)
                if n_valid >= args.max_valid_per_cell:
                    break
                rec = evaluate_case(model=model, tokenizer=tokenizer, label_token_ids=label_token_ids, row=row,
                                    layer_indices=layer_indices, num_heads=num_heads, head_dim=head_dim,
                                    n_null=args.n_null, rng=rng, max_size=args.max_cut_size)
                if rec["valid_case"]:
                    n_valid += 1
                rec["model_key"] = args.model_key
                records.append(rec)
                if (i + 1) % 10 == 0:
                    print(f"    ... {i+1}/{len(rows)} (valid={n_valid})", flush=True)
            df = pd.DataFrame(records)
            df.to_csv(ws / "custom_outputs" / f"{args.tag}_{args.model_key}_{pack}_cases.csv", index=False)
            valid = df[df["valid_case"] == True]
            found = valid[valid["cut_found"] == True]
            topk = found["topk_importance_qualifies"].dropna() if "topk_importance_qualifies" in found else pd.Series([], dtype=object)
            s = {
                "n_cases": int(len(df)), "n_valid": int(len(valid)),
                "clean_accuracy": float(df["clean_correct"].mean()) if len(df) else math.nan,
                "cut_found_rate": float(valid["cut_found"].mean()) if len(valid) else math.nan,
                "mean_cut_size": float(found["cut_size"].mean()) if len(found) else math.nan,
                "topk_importance_qualify_rate": float(topk.mean()) if len(topk) else math.nan,
                "n_topk_checked": int(len(topk)),
                "mean_random_qualify_rate": float(found["random_qualify_rate"].mean()) if len(found) else math.nan,
            }
            cell[pack] = s
            print(f"    [{pack}] {json.dumps(s)}", flush=True)
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out = ws / "custom_outputs" / f"{args.tag}_{args.model_key}_summary.json"
    out.write_text(json.dumps(cell, indent=2), encoding="utf-8")
    print(f"[e4head] wrote {out}")
    print("\n[e4head] TABLE 3 -- style row (compare against paper: cut-found 0.61, "
          "top-importance-heads 0.00, random-heads 0.00, Qwen2.5-7B):")
    for pack in args.packs:
        s = cell.get(pack, {})
        if "cut_found_rate" in s:
            print(f"  {args.model_key}/{pack}: cut_found={s['cut_found_rate']:.3f} "
                  f"topk_importance={s['topk_importance_qualify_rate']:.3f} "
                  f"random={s['mean_random_qualify_rate']:.3f}")


if __name__ == "__main__":
    main()
