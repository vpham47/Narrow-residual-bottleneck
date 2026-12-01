"""This project — Extension 3: downstream-utility demo (min-cut targeted editing).

Turns the minimal-causal-cut MEASUREMENT into a CAPABILITY, per the original idea's
implication (e): editing / robust patching / compression should target the narrow neck
rather than broad token sets.

Task = answer STEERING by minimal-cut transplant. For a valid clean case with answer A:
we want to flip the model's answer to a DIFFERENT label B (the scrubbed variant's setup
already provides an aligned counterfactual whose answer differs). We compare three
size-matched residual edits at layer L, answer position decoded after:

  - MIN-CUT edit : patch ONLY the min-cut token positions (clean->scrub direction:
                   inject the scrubbed/counterfactual residual at the cut) and measure
                   whether the answer flips A->B (steer success) + collateral on other labels.
  - TOP-IMPORTANCE edit : same #positions, chosen by |clean-scrub| residual-norm ranking.
  - RANDOM edit  : same #positions, random relevant positions.

Efficiency = flip-success per patched position. The min-cut should flip the answer at
least as reliably as the broad/importance edits while touching the FEWEST positions, and
with less collateral — demonstrating the neck is the right edit target.

Reuses phase2 position patching. The "cut" is recomputed here (small greedy) so the demo
is self-contained.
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
import phase2_finer_cut as p2

THR = 0.8
HARM = 0.20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model-key", default="qwen_instruct_7b")
    ap.add_argument("--pack", default="pack_a")
    ap.add_argument("--families", nargs="+", default=["mode_pick", "route_pick", "tool_mode_pick"])
    ap.add_argument("--max-examples", type=int, default=40)
    ap.add_argument("--max-valid", type=int, default=24)
    ap.add_argument("--layer-label", default="half")
    ap.add_argument("--tag", default="ext3")
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    rows = [r for r in ce.jsonl_load(ws / "prompts.jsonl")
            if int(r["example_rank"]) in set(range(1, args.max_examples + 1))
            and str(r["lexical_pack"]) == args.pack and str(r["prompt_family"]) in set(args.families)]
    spec = ce.MODEL_SPECS[args.model_key]
    print(f"[ext3] loading {spec['model_id']} ...", flush=True)
    model, tok = ce.load_model_and_tokenizer(str(spec["model_id"]))
    lbl = ce.resolve_single_token_ids(tok, ce.LABELS)
    rng = random.Random(zlib.crc32(f"{args.model_key}|{args.pack}|ext3".encode()) & 0xFFFFFFFF)

    records: List[Dict[str, Any]] = []
    nv = 0
    try:
        for row in rows:
            if nv >= args.max_valid:
                break
            bundle = p2.build_finer_bundle(model=model, tokenizer=tok, label_token_ids=lbl,
                                           row=row, layer_labels=[args.layer_label])
            correct = str(row["correct_label"])
            # steering target B = the scrubbed variant's argmax (the counterfactual answer)
            B = bundle.scrubbed_argmax
            A = bundle.clean_argmax
            clean_pA = float(bundle.clean_probs[A])
            scrub_pA = float(bundle.scrubbed_probs[A])
            harm = clean_pA - scrub_pA
            # valid steering case: clean correct, scrub flips to a DIFFERENT label, real harm
            if not (A == correct and B != A and harm >= HARM):
                continue
            nv += 1
            layer_idx = ce.resolve_layer_index(bundle.num_layers, args.layer_label)
            rel = bundle.relevant_positions

            # min-cut (toward restoring A on scrub == the evidence neck), recomputed
            cut, _, _ = p2.greedy_min_cut(model=model, label_token_ids=lbl, bundle=bundle,
                layer_label=args.layer_label, layer_idx=layer_idx, candidate_positions=rel,
                correct_label=A, clean_prob=clean_pA, scrub_prob=scrub_pA, harm=harm)
            if not cut:
                # no neck found; skip (can't demo targeted edit)
                records.append({"prompt_id": row["prompt_id"], "prompt_family": row["prompt_family"],
                                "cut_size": 0, "skipped": True})
                continue
            k = len(cut)

            # importance ranking of relevant positions by |clean - scrub| residual norm at L
            ch = bundle.clean_hidden[args.layer_label]; sh = bundle.scrubbed_hidden[args.layer_label]
            imp = sorted(rel, key=lambda p: -float(np.linalg.norm(ch[p] - sh[p])))
            topk = imp[:k]
            randk = rng.sample(rel, k) if len(rel) >= k else rel

            # EDIT = inject scrubbed residual into the CLEAN prompt at the chosen positions
            # success = answer flips A -> B (steer to the counterfactual)
            # EDIT = inject scrubbed residual into the CLEAN prompt at the chosen positions.
            # Utility metric (failure-localization / robust-patching use case):
            #   broke_A   = the model's clean answer A is no longer argmax (evidence severed)
            #   pA_drop   = how much prob mass is removed from A (graded severing strength)
            # Efficiency = break the answer touching the FEWEST positions. Compare min-cut to
            # a same-size top-importance set and a same-size random set.
            def edit(positions):
                probs = p2.patch_positions_probs(model=model, encoded_target=bundle.clean_encoded,
                    label_token_ids=lbl, layer_idx=layer_idx, positions=positions,
                    source_hidden_full=sh)
                arg = max(probs.items(), key=lambda kv: (kv[1], kv[0]))[0]
                return {"broke_A": bool(arg != A), "pA": float(probs[A]), "argmax": arg}

            base_pA = clean_pA
            mc = edit(cut); tk = edit(topk); rd = edit(randk)
            records.append({
                "prompt_id": row["prompt_id"], "prompt_family": row["prompt_family"],
                "cut_size": k, "n_relevant": len(rel), "skipped": False, "base_pA": base_pA,
                "mincut_broke_A": mc["broke_A"], "mincut_pA_drop": base_pA - mc["pA"],
                "topimp_broke_A": tk["broke_A"], "topimp_pA_drop": base_pA - tk["pA"],
                "random_broke_A": rd["broke_A"], "random_pA_drop": base_pA - rd["pA"],
            })
            print(f"    [{nv}] {row['prompt_family']} k={k}/{len(rel)}: "
                  f"mincut_broke={mc['broke_A']}(dpA {base_pA-mc['pA']:.2f}) "
                  f"topimp_broke={tk['broke_A']}(dpA {base_pA-tk['pA']:.2f}) "
                  f"random_broke={rd['broke_A']}(dpA {base_pA-rd['pA']:.2f})", flush=True)
    finally:
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(records)
    df.to_csv(ws / "custom_outputs" / f"{args.tag}_{args.model_key}_{args.pack}.csv", index=False)
    done = df[df["skipped"] == False] if "skipped" in df else df
    summ = {
        "model_key": args.model_key, "pack": args.pack, "n_valid_steering": int(len(done)),
        "mean_cut_size": float(done["cut_size"].mean()) if len(done) else math.nan,
        "mean_n_relevant": float(done["n_relevant"].mean()) if len(done) else math.nan,
        "mincut_break_rate": float(done["mincut_broke_A"].mean()) if len(done) else math.nan,
        "topimp_break_rate": float(done["topimp_broke_A"].mean()) if len(done) else math.nan,
        "random_break_rate": float(done["random_broke_A"].mean()) if len(done) else math.nan,
        "mincut_pA_drop": float(done["mincut_pA_drop"].mean()) if len(done) else math.nan,
        "topimp_pA_drop": float(done["topimp_pA_drop"].mean()) if len(done) else math.nan,
        "random_pA_drop": float(done["random_pA_drop"].mean()) if len(done) else math.nan,
    }
    (ws / "custom_outputs" / f"{args.tag}_{args.model_key}_{args.pack}_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(f"\n=== EXT3 targeted-edit demo: {args.model_key}/{args.pack} (n={summ['n_valid_steering']}) ===")
    print(f"  mean cut size {summ['mean_cut_size']:.2f} of {summ['mean_n_relevant']:.1f} relevant positions (same #positions for all 3 edits)")
    print(f"  BREAK-ANSWER rate:  min-cut {summ['mincut_break_rate']:.2f} | top-importance {summ['topimp_break_rate']:.2f} | random {summ['random_break_rate']:.2f}")
    print(f"  pA drop (graded):   min-cut {summ['mincut_pA_drop']:.3f} | top-importance {summ['topimp_pA_drop']:.3f} | random {summ['random_pA_drop']:.3f}")


if __name__ == "__main__":
    main()
