"""Panel d extension -- fixed-cut fine depth sweep (GPU job, run on the HPC).

The existing layer-band result (layerband_cut.py, Appendix R / Fig. 1e) RE-
SEARCHES for a cut independently at 5 coarse depths -- it answers "where can
A cut still be found", which collapses to a handful of points and cannot
support a defensible changepoint fit.

This script asks the more informative question: take the cut ALREADY located
at the paper's default mid-depth layer, and ask where THAT SAME position
set's own restore/ablate SCORE lives as you evaluate it (no re-search) at
EVERY layer in the network. This is a fixed patch-set, swept-evaluation-site
sweep -- exactly the object the paper's own layer-band section wants
("where does THIS cut's information live", not "where can a cut be found").

Cost: one extra forward pass per side (clean/scrub) to capture hidden states
at ALL layers simultaneously (output_hidden_states=True is one pass
regardless of how many layers you read back), then 2 forward passes
(restore-patch + ablate-patch) PER LAYER PER CASE -- ~28 x n_cases x 2 for a
28-layer model, matching the "2 forward passes x n_layers x n_cases" estimate
this was derived from.

Output: one row per (case, layer), including both ARGMAX conditions
(argmax_res_correct, argmax_abl_flipped) alongside the two scores, not just
the combined `qualifies` bool -- so downstream analysis can reconstruct the
exact Eq. 4 predicate rather than approximate it.

DECISION (locked in): this fixed-cut sweep retires the coarse 5-point
re-search grid (layerband_cut.py / the paper's Fig. 1e) as Panel D's main
object. Raising the re-search grid's n to make its CIs defensible (n=10
currently gives e.g. 0.40 [0.17, 0.69]) would cost as much as this sweep for
a strictly worse, redundant companion -- this sweep answers the better
question ("where does THIS cut's information live") at full layer
resolution, so the coarse grid is not run further; retire Fig. 1e once this
exists.

The changepoint fit + bootstrap CI (both models, both restore/ablate, plus
the cross-family normalized-depth invariance test) is a CPU-only analysis
step -- see viz/panelD_changepoint_analysis.py.

Usage (HPC):
    python panelD_fixed_cut_depth_sweep.py --workspace . --model-key qwen_instruct_7b \
        --packs pack_a pack_b --max-examples 60 --max-valid-per-cell 40 --tag panelD_fine
    python panelD_fixed_cut_depth_sweep.py --workspace . --model-key gemma2_it_9b \
        --packs pack_a --max-examples 60 --max-valid-per-cell 40 --tag panelD_fine
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import zlib
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

import custom_experiment as ce
import phase2_finer_cut as p2


def capture_all_layer_hidden(*, model, encoded, label_token_ids):
    """One forward pass, hidden state [seq,d] at EVERY layer (not a subset)."""
    with torch.no_grad():
        out = model(input_ids=encoded.input_ids, attention_mask=encoded.attention_mask,
                    position_ids=encoded.position_ids, output_hidden_states=True,
                    use_cache=False, return_dict=True)
    logits = out.logits[0, encoded.prompt_len - 1].float().detach()
    probs = ce.restricted_probs(logits, label_token_ids, ce.LABELS)
    num_hidden_states = len(out.hidden_states)  # embeddings + each block output
    hidden = {li: out.hidden_states[li][0].detach().float().cpu().numpy().astype(np.float32)
              for li in range(num_hidden_states)}
    return probs, hidden


def evaluate_case_fixed_cut_sweep(
    *, model, tokenizer, label_token_ids, row, locate_layer_label, rng, thr=0.8,
) -> List[Dict[str, Any]]:
    device = ce.model_input_device(model)
    clean_enc = ce.encode_prompt(tokenizer, device, ce.render_segments(row, scrubbed=False))
    scrub_enc = ce.encode_prompt(tokenizer, device, ce.render_segments(row, scrubbed=True))
    for g in ce.GROUP_ORDER:
        if len(clean_enc.group_positions[g]) != len(scrub_enc.group_positions[g]):
            return []
    clean_probs, clean_hidden = capture_all_layer_hidden(model=model, encoded=clean_enc, label_token_ids=label_token_ids)
    scrub_probs, scrub_hidden = capture_all_layer_hidden(model=model, encoded=scrub_enc, label_token_ids=label_token_ids)
    num_layers = ce.infer_num_layers(model)
    correct = str(row["correct_label"])
    clean_prob = float(clean_probs[correct]); scrub_prob = float(scrub_probs[correct])
    harm = clean_prob - scrub_prob
    clean_argmax = max(clean_probs.items(), key=lambda kv: (kv[1], kv[0]))[0]
    valid = bool(clean_argmax == correct and harm >= 0.20)
    if not valid:
        return []

    relevant_groups = json.loads(str(row["relevant_groups_json"]))
    relevant_positions = sorted({p for g in relevant_groups for p in clean_enc.group_positions[g]})

    # 1) locate the cut ONCE at the standard mid-depth layer (search, as usual)
    locate_idx = ce.resolve_layer_index(num_layers, locate_layer_label)
    locate_bundle = p2.FinerBundle(
        row=row, clean_encoded=clean_enc, scrubbed_encoded=scrub_enc,
        clean_probs=clean_probs, scrubbed_probs=scrub_probs, clean_argmax=clean_argmax,
        scrubbed_argmax=max(scrub_probs.items(), key=lambda kv: (kv[1], kv[0]))[0],
        num_layers=num_layers,
        clean_hidden={locate_layer_label: clean_hidden[locate_idx]},
        scrubbed_hidden={locate_layer_label: scrub_hidden[locate_idx]},
        relevant_positions=relevant_positions,
        all_evidence_positions=sorted({p for g in ce.GROUP_ORDER for p in clean_enc.group_positions[g]}),
    )
    cut, rs0, as0 = p2.greedy_min_cut(
        model=model, label_token_ids=label_token_ids, bundle=locate_bundle, layer_label=locate_layer_label,
        layer_idx=locate_idx, candidate_positions=relevant_positions, correct_label=correct,
        clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm, thr=thr,
    )
    if not cut:
        return []

    # 2) evaluate THAT fixed position set at every layer -- no re-search
    rows: List[Dict[str, Any]] = []
    for li in range(1, num_layers):
        lab = f"L{li}"
        eval_bundle = p2.FinerBundle(
            row=row, clean_encoded=clean_enc, scrubbed_encoded=scrub_enc,
            clean_probs=clean_probs, scrubbed_probs=scrub_probs, clean_argmax=clean_argmax,
            scrubbed_argmax=locate_bundle.scrubbed_argmax, num_layers=num_layers,
            clean_hidden={lab: clean_hidden[li]}, scrubbed_hidden={lab: scrub_hidden[li]},
            relevant_positions=relevant_positions, all_evidence_positions=locate_bundle.all_evidence_positions,
        )
        rs, as_, ra, aa = p2.joint_scores_for_positions(
            model=model, label_token_ids=label_token_ids, bundle=eval_bundle, layer_label=lab,
            layer_idx=li, positions=cut, correct_label=correct,
            clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm,
        )
        rows.append({
            "prompt_id": str(row["prompt_id"]), "layer_index": li, "layer_frac": round(li / num_layers, 4),
            "num_layers": num_layers, "locate_layer_index": locate_idx, "cut_size": len(cut),
            "cut_positions_json": json.dumps(cut), "harm": harm,
            "restore": rs, "ablate": as_,
            "argmax_res_correct": bool(ra == correct), "argmax_abl_flipped": bool(aa != correct),
            "qualifies": bool(p2.qualifies(rs, as_, ra, aa, correct, thr)),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--packs", nargs="+", default=["pack_a"])
    ap.add_argument("--max-examples", type=int, default=60)
    ap.add_argument("--locate-layer-label", default="half")
    ap.add_argument("--max-valid-per-cell", type=int, default=40)
    ap.add_argument("--families", nargs="+", default=None)
    ap.add_argument("--tag", default="panelD_fine")
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    rows_all = ce.jsonl_load(ws / "prompts.jsonl")
    if args.families:
        rows_all = [r for r in rows_all if str(r["prompt_family"]) in set(args.families)]
    ranks = set(range(1, args.max_examples + 1))
    spec = ce.MODEL_SPECS[args.model_key]
    print(f"[panelD_fine] loading {spec['model_id']} ...", flush=True)
    model, tokenizer = ce.load_model_and_tokenizer(str(spec["model_id"]))
    label_token_ids = ce.resolve_single_token_ids(tokenizer, ce.LABELS)
    try:
        for pack in args.packs:
            rng = random.Random(zlib.crc32(f"panelD|{args.model_key}|{pack}".encode()) & 0xFFFFFFFF)
            rows = [r for r in rows_all if int(r["example_rank"]) in ranks and str(r["lexical_pack"]) == pack]
            print(f"[panelD_fine] {args.model_key}/{pack}: {len(rows)} prompts", flush=True)
            recs: List[Dict[str, Any]] = []
            n_valid = 0
            for i, row in enumerate(rows):
                if n_valid >= args.max_valid_per_cell:
                    break
                case_rows = evaluate_case_fixed_cut_sweep(
                    model=model, tokenizer=tokenizer, label_token_ids=label_token_ids, row=row,
                    locate_layer_label=args.locate_layer_label, rng=rng,
                )
                if case_rows:
                    n_valid += 1
                    for r in case_rows:
                        r["model_key"] = args.model_key
                        r["pack"] = pack
                    recs.extend(case_rows)
                if (i + 1) % 5 == 0:
                    print(f"    ... {i+1}/{len(rows)} (cases with a cut={n_valid})", flush=True)
            df = pd.DataFrame(recs)
            out_path = ws / "custom_outputs" / f"{args.tag}_{args.model_key}_{pack}_cases.csv"
            df.to_csv(out_path, index=False)
            print(f"    [{pack}] wrote {out_path} ({len(df)} rows, {n_valid} cases x up to num_layers-1 rows each)", flush=True)
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print("[panelD_fine] done. Copy custom_outputs/panelD_fine_*_cases.csv back and run "
          "viz/panelD_changepoint_analysis.py")


if __name__ == "__main__":
    main()
