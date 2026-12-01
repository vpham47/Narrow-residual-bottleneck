"""Phase 2 finer-grained causal cut + permutation null for This project.

Phase 1 established that, once the power leak is fixed (7B, diversified prompts),
jointly sufficient-and-necessary cuts are reliably NARROW at the token-GROUP level
(narrow_cut_rate 0.91-0.95 across both packs, mean_min_cut_size ~2.0). But a
2-of-3-relevant-group cut is a coarse object. Phase 2 sharpens the cut along the
axes the original idea names and adds the statistical control the prior cycle
lacked:

  1. FINER UNITS: search the min cut over individual TOKEN POSITIONS inside the
     relevant groups (a position-level residual cut), via greedy min-cut, instead
     of whole token groups. This tests whether the neck inside the 2 groups is
     actually smaller.
  2. LAYER BAND: optionally pick the layer (within a late band) that yields the
     narrowest qualifying cut, rather than a single locked 'half' layer.
  3. PERMUTATION NULL: for every found cut of size k, draw size-matched RANDOM
     position cuts (from the relevant-group positions, and from all evidence
     positions) and measure how often a random cut also qualifies. This is the
     decisive control: the found cut is a real bottleneck only if random
     size-matched cuts rarely rescue+sever. It also doubles as the necessity
     control (severing the true cut disconnects evidence->answer while a
     size-matched random cut does not).

Honest scope: this is a position-level residual cut (finer than token-group, the
plan's units (a)). Full per-head writer-unit edges (alpha @ W2) are the next
refinement; this module deliberately keeps the SAME dual restore>=0.8 AND
ablate>=0.8 qualification as the prior cycle so results are comparable.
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
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

import custom_experiment as ce


# ----------------------------- full-hidden capture -----------------------------

@dataclass
class FinerBundle:
    row: Dict[str, Any]
    clean_encoded: ce.EncodedPrompt
    scrubbed_encoded: ce.EncodedPrompt
    clean_probs: Dict[str, float]
    scrubbed_probs: Dict[str, float]
    clean_argmax: str
    scrubbed_argmax: str
    num_layers: int
    # full layer hidden states keyed by layer label -> [seq, d]
    clean_hidden: Dict[str, np.ndarray]
    scrubbed_hidden: Dict[str, np.ndarray]
    # evidence positions: relevant-group positions (the cut search space)
    relevant_positions: List[int]
    # all evidence-group positions (relevant + distractor groups), for the null
    all_evidence_positions: List[int]


def capture_probs_and_full_hidden(
    *, model, encoded: ce.EncodedPrompt, label_token_ids: Dict[str, int], layer_labels: Sequence[str]
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    num_layers = ce.infer_num_layers(model)
    layer_indices = {lab: ce.resolve_layer_index(num_layers, lab) for lab in layer_labels}
    with torch.no_grad():
        out = model(
            input_ids=encoded.input_ids,
            attention_mask=encoded.attention_mask,
            position_ids=encoded.position_ids,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
    logits = out.logits[0, encoded.prompt_len - 1].float().detach()
    probs = ce.restricted_probs(logits, label_token_ids, ce.LABELS)
    hidden: Dict[str, np.ndarray] = {}
    for lab, idx in layer_indices.items():
        hidden[lab] = out.hidden_states[idx][0].detach().float().cpu().numpy().astype(np.float32)
    return probs, hidden


def build_finer_bundle(
    *, model, tokenizer, label_token_ids: Dict[str, int], row: Dict[str, Any], layer_labels: Sequence[str]
) -> FinerBundle:
    device = ce.model_input_device(model)
    clean_encoded = ce.encode_prompt(tokenizer, device, ce.render_segments(row, scrubbed=False))
    scrubbed_encoded = ce.encode_prompt(tokenizer, device, ce.render_segments(row, scrubbed=True))
    for g in ce.GROUP_ORDER:
        if len(clean_encoded.group_positions[g]) != len(scrubbed_encoded.group_positions[g]):
            raise RuntimeError(f"Group tokenization mismatch prompt_id={row['prompt_id']} group={g}")
    clean_probs, clean_hidden = capture_probs_and_full_hidden(
        model=model, encoded=clean_encoded, label_token_ids=label_token_ids, layer_labels=layer_labels
    )
    scrubbed_probs, scrubbed_hidden = capture_probs_and_full_hidden(
        model=model, encoded=scrubbed_encoded, label_token_ids=label_token_ids, layer_labels=layer_labels
    )
    relevant_groups = json.loads(str(row["relevant_groups_json"]))
    relevant_positions: List[int] = []
    for g in relevant_groups:
        relevant_positions.extend(clean_encoded.group_positions[g])
    all_evidence_positions: List[int] = []
    for g in ce.GROUP_ORDER:
        all_evidence_positions.extend(clean_encoded.group_positions[g])
    clean_argmax = max(clean_probs.items(), key=lambda kv: (kv[1], kv[0]))[0]
    scrubbed_argmax = max(scrubbed_probs.items(), key=lambda kv: (kv[1], kv[0]))[0]
    return FinerBundle(
        row=row,
        clean_encoded=clean_encoded,
        scrubbed_encoded=scrubbed_encoded,
        clean_probs=clean_probs,
        scrubbed_probs=scrubbed_probs,
        clean_argmax=clean_argmax,
        scrubbed_argmax=scrubbed_argmax,
        num_layers=ce.infer_num_layers(model),
        clean_hidden=clean_hidden,
        scrubbed_hidden=scrubbed_hidden,
        relevant_positions=sorted(set(relevant_positions)),
        all_evidence_positions=sorted(set(all_evidence_positions)),
    )


# ----------------------------- position-level patching -----------------------------

def patch_positions_probs(
    *, model, encoded_target: ce.EncodedPrompt, label_token_ids: Dict[str, int], layer_idx: int,
    positions: Sequence[int], source_hidden_full: np.ndarray,
) -> Dict[str, float]:
    """Patch the residual at `positions` (layer input) with source_hidden_full[pos]."""
    decoder_layers = ce.resolve_decoder_layers(model)
    device = ce.model_input_device(model)
    pos_list = list(positions)
    src = torch.tensor(source_hidden_full[pos_list, :], device=device)
    applied = {"done": False}

    def pre_hook(module, args):
        if applied["done"]:
            return None
        hidden = args[0]
        if not torch.is_tensor(hidden) or hidden.ndim != 3:
            return None
        if int(hidden.shape[1]) != encoded_target.prompt_len:
            return None
        patched = hidden.clone()
        patched[0, pos_list, :] = src.to(dtype=patched.dtype)
        applied["done"] = True
        return (patched, *args[1:])

    handle = decoder_layers[layer_idx].register_forward_pre_hook(pre_hook)
    try:
        with torch.no_grad():
            out = model(
                input_ids=encoded_target.input_ids,
                attention_mask=encoded_target.attention_mask,
                position_ids=encoded_target.position_ids,
                output_hidden_states=False,
                use_cache=False,
                return_dict=True,
            )
    finally:
        handle.remove()
    logits = out.logits[0, encoded_target.prompt_len - 1].float().detach()
    return ce.restricted_probs(logits, label_token_ids, ce.LABELS)


def joint_scores_for_positions(
    *, model, label_token_ids, bundle: FinerBundle, layer_label: str, layer_idx: int,
    positions: Sequence[int], correct_label: str, clean_prob: float, scrub_prob: float, harm: float,
) -> Tuple[float, float, str, str]:
    restored = patch_positions_probs(
        model=model, encoded_target=bundle.scrubbed_encoded, label_token_ids=label_token_ids,
        layer_idx=layer_idx, positions=positions, source_hidden_full=bundle.clean_hidden[layer_label],
    )
    ablated = patch_positions_probs(
        model=model, encoded_target=bundle.clean_encoded, label_token_ids=label_token_ids,
        layer_idx=layer_idx, positions=positions, source_hidden_full=bundle.scrubbed_hidden[layer_label],
    )
    r_arg = max(restored.items(), key=lambda kv: (kv[1], kv[0]))[0]
    a_arg = max(ablated.items(), key=lambda kv: (kv[1], kv[0]))[0]
    restore_score = ce.normalized_delta(float(restored[correct_label]) - scrub_prob, harm)
    ablate_score = ce.normalized_delta(clean_prob - float(ablated[correct_label]), harm)
    return restore_score, ablate_score, r_arg, a_arg


def qualifies(restore_score, ablate_score, r_arg, a_arg, correct_label, thr=0.8) -> bool:
    return bool(
        pd.notna(restore_score) and pd.notna(ablate_score)
        and restore_score >= thr and ablate_score >= thr
        and r_arg == correct_label and a_arg != correct_label
    )


def greedy_min_cut(
    *, model, label_token_ids, bundle: FinerBundle, layer_label: str, layer_idx: int,
    candidate_positions: List[int], correct_label, clean_prob, scrub_prob, harm, thr=0.8, max_size=None,
) -> Tuple[List[int], float, float]:
    """Greedy forward selection: add the position maximizing min(restore,ablate)
    until the cumulative set qualifies (restore>=thr AND ablate>=thr). Returns the
    qualifying set (or [] if none up to max_size)."""
    if max_size is None:
        max_size = len(candidate_positions)
    chosen: List[int] = []
    remaining = list(candidate_positions)
    while remaining and len(chosen) < max_size:
        best_pos, best_min, best_scores = None, -math.inf, None
        for pos in remaining:
            trial = chosen + [pos]
            rs, as_, ra, aa = joint_scores_for_positions(
                model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
                layer_idx=layer_idx, positions=trial, correct_label=correct_label,
                clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm,
            )
            m = min(rs if pd.notna(rs) else -9, as_ if pd.notna(as_) else -9)
            if m > best_min:
                best_min, best_pos, best_scores = m, pos, (rs, as_, ra, aa)
        chosen.append(best_pos)
        remaining.remove(best_pos)
        rs, as_, ra, aa = best_scores
        if qualifies(rs, as_, ra, aa, correct_label, thr):
            return chosen, float(rs), float(as_)
    return [], math.nan, math.nan


def permutation_null(
    *, model, label_token_ids, bundle: FinerBundle, layer_label, layer_idx, cut_size: int,
    pool_positions: List[int], exclude: List[int], correct_label, clean_prob, scrub_prob, harm,
    n_samples: int, rng: random.Random, thr=0.8,
) -> float:
    """Fraction of size-matched RANDOM position cuts (from pool) that also qualify.

    `exclude` (the true cut) is accepted for signature symmetry but intentionally
    NOT removed: the null draws size-k subsets from the full position pool, so a
    fair-size-matched random cut may by chance overlap the true cut. We reject only
    the exact true-cut draw to avoid trivially re-scoring it."""
    pool = list(dict.fromkeys(pool_positions))
    exclude_set = set(exclude)
    if len(pool) < cut_size or cut_size == 0:
        return math.nan
    qual = 0
    for _ in range(n_samples):
        sample = rng.sample(pool, cut_size)
        if set(sample) == exclude_set:
            sample = rng.sample(pool, cut_size)
        rs, as_, ra, aa = joint_scores_for_positions(
            model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
            layer_idx=layer_idx, positions=sample, correct_label=correct_label,
            clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm,
        )
        if qualifies(rs, as_, ra, aa, correct_label, thr):
            qual += 1
    return qual / n_samples


# ----------------------------- per-case driver -----------------------------

def evaluate_case(
    *, model, label_token_ids, bundle: FinerBundle, layer_label: str, n_null: int, rng: random.Random,
    harm_threshold=0.20, thr=0.8,
) -> Dict[str, Any]:
    row = bundle.row
    correct_label = str(row["correct_label"])
    clean_prob = float(bundle.clean_probs[correct_label])
    scrub_prob = float(bundle.scrubbed_probs[correct_label])
    harm = clean_prob - scrub_prob
    valid = bool(bundle.clean_argmax == correct_label and harm >= harm_threshold)
    layer_idx = ce.resolve_layer_index(bundle.num_layers, layer_label)
    rec: Dict[str, Any] = {
        "prompt_id": str(row["prompt_id"]), "prompt_family": str(row["prompt_family"]),
        "lexical_pack": str(row["lexical_pack"]), "example_rank": int(row["example_rank"]),
        "correct_label": correct_label, "layer_label": layer_label,
        "clean_correct": bool(bundle.clean_argmax == correct_label),
        "harm": harm, "valid_case": valid,
        "n_relevant_positions": len(bundle.relevant_positions),
    }
    if not valid:
        rec.update({"cut_found": False, "pos_min_cut_size": math.nan, "narrow_cut_case": False,
                    "singleton_cut_case": False, "null_qualify_rate": math.nan,
                    "null_relevant_qualify_rate": math.nan, "min_cut_positions_json": "[]"})
        return rec
    cut, rs, as_ = greedy_min_cut(
        model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
        layer_idx=layer_idx, candidate_positions=bundle.relevant_positions, correct_label=correct_label,
        clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm, thr=thr,
    )
    found = len(cut) > 0
    k = len(cut)
    null_rel = math.nan
    null_all = math.nan
    if found:
        # Null A: random size-k subsets from the relevant-group positions (hardest null)
        null_rel = permutation_null(
            model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
            layer_idx=layer_idx, cut_size=k, pool_positions=bundle.relevant_positions, exclude=cut,
            correct_label=correct_label, clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm,
            n_samples=n_null, rng=rng, thr=thr,
        )
        # Null B: random size-k subsets from ALL evidence positions (incl. distractors)
        null_all = permutation_null(
            model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
            layer_idx=layer_idx, cut_size=k, pool_positions=bundle.all_evidence_positions, exclude=cut,
            correct_label=correct_label, clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm,
            n_samples=n_null, rng=rng, thr=thr,
        )
    rec.update({
        "cut_found": found,
        "pos_min_cut_size": float(k) if found else math.nan,
        "narrow_cut_case": bool(found and k <= 2),
        "singleton_cut_case": bool(found and k == 1),
        "restore_score": float(rs) if found else math.nan,
        "ablate_score": float(as_) if found else math.nan,
        "null_relevant_qualify_rate": null_rel,
        "null_qualify_rate": null_all,
        "min_cut_positions_json": json.dumps(cut),
    })
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--packs", nargs="+", default=["pack_a", "pack_b"])
    ap.add_argument("--max-examples", type=int, default=60)
    ap.add_argument("--min-rank", type=int, default=1,
                    help="lowest example_rank to include (default 1 = no change to prior "
                         "behavior). Use with --max-examples to process only a NEW range of "
                         "ranks (e.g. --min-rank 61 --max-examples 120) without recomputing "
                         "ranks already processed in a previous run.")
    ap.add_argument("--layer-label", default="half")
    ap.add_argument("--n-null", type=int, default=15)
    ap.add_argument("--max-valid-per-cell", type=int, default=120,
                    help="Cap valid cases scored per cell to bound runtime.")
    ap.add_argument("--load-in-8bit", action="store_true",
                    help="Load the model with bitsandbytes int8 quantization (for large "
                         "checkpoints, e.g. Gemma2-27B, that don't fit a single GPU in bf16).")
    ap.add_argument("--families", nargs="+", default=None,
                    help="restrict to these prompt families (e.g. OLMo2, which per "
                         "site_audit_results.md can only solve mode_pick+route_pick under "
                         "this prompt format). Default: no restriction, all families.")
    ap.add_argument("--tag", default="phase2")
    args = ap.parse_args()

    workspace = Path(args.workspace).resolve()
    rows_all = ce.jsonl_load(workspace / "prompts.jsonl")
    if args.families:
        rows_all = [r for r in rows_all if str(r["prompt_family"]) in set(args.families)]
    ranks = set(range(args.min_rank, args.max_examples + 1))
    spec = ce.MODEL_SPECS[args.model_key]
    print(f"[phase2] loading {spec['model_id']} (load_in_8bit={args.load_in_8bit}, "
          f"families={args.families or 'all'}) ...", flush=True)
    model, tokenizer = ce.load_model_and_tokenizer(str(spec["model_id"]), load_in_8bit=args.load_in_8bit)
    label_token_ids = ce.resolve_single_token_ids(tokenizer, ce.LABELS)
    cell_summaries: Dict[str, Any] = {}
    try:
        for pack in args.packs:
            rng = random.Random(zlib.crc32(f"{args.model_key}|{pack}".encode()) & 0xFFFFFFFF)
            rows = [r for r in rows_all if int(r["example_rank"]) in ranks and str(r["lexical_pack"]) == pack]
            print(f"[phase2] {args.model_key}/{pack}: {len(rows)} prompts", flush=True)
            records: List[Dict[str, Any]] = []
            n_valid_scored = 0
            for i, row in enumerate(rows):
                bundle = build_finer_bundle(
                    model=model, tokenizer=tokenizer, label_token_ids=label_token_ids,
                    row=row, layer_labels=[args.layer_label],
                )
                # cheap validity precheck to honor the per-cell cap on the expensive search
                correct = str(row["correct_label"])
                harm = float(bundle.clean_probs[correct]) - float(bundle.scrubbed_probs[correct])
                pre_valid = bundle.clean_argmax == correct and harm >= 0.20
                if pre_valid and n_valid_scored >= args.max_valid_per_cell:
                    continue
                rec = evaluate_case(
                    model=model, label_token_ids=label_token_ids, bundle=bundle,
                    layer_label=args.layer_label, n_null=args.n_null, rng=rng,
                )
                if rec["valid_case"]:
                    n_valid_scored += 1
                rec["model_key"] = args.model_key
                rec["parameter_scale"] = spec["parameter_scale"]
                rec["model_family"] = spec["model_family"]
                records.append(rec)
                if (i + 1) % 20 == 0:
                    print(f"    ... {i+1}/{len(rows)} (valid scored={n_valid_scored})", flush=True)
            df = pd.DataFrame(records)
            df.to_csv(workspace / "custom_outputs" / f"{args.tag}_{args.model_key}_{pack}_cases.csv", index=False)
            valid = df[df["valid_case"]]
            found = valid[valid["cut_found"]]
            s = {
                "n_cases": int(len(df)), "n_valid": int(len(valid)),
                "clean_accuracy": float(df["clean_correct"].mean()) if len(df) else math.nan,
                "cut_found_rate": float(valid["cut_found"].mean()) if len(valid) else math.nan,
                "pos_narrow_cut_rate": float(valid["narrow_cut_case"].mean()) if len(valid) else math.nan,
                "pos_singleton_cut_rate": float(valid["singleton_cut_case"].mean()) if len(valid) else math.nan,
                "mean_pos_min_cut_size": float(found["pos_min_cut_size"].mean()) if len(found) else math.nan,
                "mean_null_relevant_qualify_rate": float(found["null_relevant_qualify_rate"].mean()) if len(found) else math.nan,
                "mean_null_all_qualify_rate": float(found["null_qualify_rate"].mean()) if len(found) else math.nan,
            }
            cell_summaries[pack] = s
            print(f"    [{pack}] {json.dumps(s)}", flush=True)
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out = workspace / "custom_outputs" / f"{args.tag}_{args.model_key}_summary.json"
    out.write_text(json.dumps(cell_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[phase2] wrote {out}")
    for pack, s in cell_summaries.items():
        # G2: pos narrow cut common AND true cut beats the null (low null qualify rate)
        g2 = (s["cut_found_rate"] >= 0.5 and s["pos_narrow_cut_rate"] >= 0.5
              and s["mean_null_relevant_qualify_rate"] <= 0.5 * max(s["cut_found_rate"], 1e-9))
        print(f"  G2[{args.model_key}/{pack}]: cut_found={s['cut_found_rate']:.2f} "
              f"pos_narrow={s['pos_narrow_cut_rate']:.2f} singleton={s['pos_singleton_cut_rate']:.2f} "
              f"mean_size={s['mean_pos_min_cut_size']:.2f} null_rel={s['mean_null_relevant_qualify_rate']:.3f} "
              f"null_all={s['mean_null_all_qualify_rate']:.3f} -> G2 {'PASS' if g2 else 'check'}")


if __name__ == "__main__":
    main()
