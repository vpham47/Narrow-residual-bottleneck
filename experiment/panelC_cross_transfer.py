"""Panel c extension -- corruption cross-transfer (GPU job, run on the HPC).

Extends the existing corruption-robustness result (which only shows that a
cut CAN be found under each of 3 corruption methods, and that located
POSITIONS overlap by Jaccard) with the actual missing quantity: does the cut
LOCATED under corruption method A still dual-QUALIFY when SCORED against
corruption method B's clean/scrub pair, at the exact same positions? That is
a restore/ablate SCORE-level transfer test, not a positional-overlap test.

Reuses e5_corruption_robustness.build_items (identical item construction:
three parallel corruptions of the same clean SQuAD item, same char span) and
ext4b_freeform_qa's task-agnostic sc()/qual() primitives. Because all three
corruptions share the identical clean encoding `ec` and evidence_positions,
transferring a cut from method A to method B needs only method B's own
scrubbed encoding/hidden state (`es_B`, `sh_B`) -- no new patching code.

Per the cost/direction analysis this was derived from: for every item, cuts
are located independently under all 3 methods (as in e5), then EVERY ordered
pair (A -> B) with A != B and a cut found under A is scored against B. The
hard, headline direction is length-matched -> near-miss (locate under the
easy default, evaluate under the hardest, most contextually confusable
corruption) -- flag that pair as primary in the output and in the figure.

This version writes the statistics needed by the figure spec directly into the
CSV:
  - a SELF row (A -> A) for the reference condition in the same table as the
    held-out transfer rows,
  - both argmax flags for every scored condition,
  - the dual-min score min(restore, ablate),
  - item-level flags for whether all 3 corruption methods were valid and
    whether all 3 actually produced a cut (the 3-way-intersection subset used
    by the main-text figure).

Cost: ~2 forward passes per (item, ordered pair with a found cut) on top of
the item-building cost already paid by e5 itself -- cheap, per the original
"~400 forward passes total" estimate for n~34/31 items x up to 6 ordered pairs.

Usage (HPC):
    python panelC_cross_transfer.py --workspace . --model-key qwen_instruct_7b \
        --shards 0 1 --n-items 400 --max-valid 40 --tag panelC_xfer
    python panelC_cross_transfer.py --workspace . --model-key gemma2_it_9b \
        --shards 0 1 --n-items 400 --max-valid 40 --tag panelC_xfer
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch

import custom_experiment as ce
import ext4b_freeform_qa as e4
from e5_corruption_robustness import METHODS, build_items

PRIMARY_PAIR = ("lengthmatched", "nearmiss")  # locate-easy -> evaluate-hard: lead with this one


def dual_min(restore: float, ablate: float) -> float:
    if pd.notna(restore) and pd.notna(ablate):
        return float(min(restore, ablate))
    return math.nan


def locate_cut(*, model, L, ec, es, ch, sh, tgt, clean_p, scrub_p, harm, span, max_cut):
    """Identical inline greedy loop to e5_corruption_robustness.evaluate_item's
    per-method search, factored out so it can be called once per method here."""
    chosen: List[int] = []
    remaining = list(span)
    cut: List[int] = []
    rs_final = as_final = math.nan
    ra_final = aa_final = None
    while remaining and len(chosen) < max_cut:
        best, bm, bs = None, -math.inf, None
        for pp in remaining:
            rs, as_, ra, aa = e4.sc(model, L, ec, es, ch, sh, chosen + [pp], tgt, clean_p, scrub_p, harm)
            m = min(rs if rs == rs else -9, as_ if as_ == as_ else -9)
            if m > bm:
                bm, best, bs = m, pp, (rs, as_, ra, aa)
        chosen.append(best)
        remaining.remove(best)
        if e4.qual(*bs, tgt):
            cut = list(chosen)
            rs_final, as_final = bs[0], bs[1]
            ra_final, aa_final = bs[2], bs[3]
            break
    return cut, rs_final, as_final, ra_final, aa_final


def evaluate_item_crosstransfer(*, model, tok, dev, L, item: Dict[str, Any], max_cut: int) -> List[Dict[str, Any]]:
    pre = "Read the passage and answer the question with the exact answer span.\n\nPassage: "
    post = f"\n\nQuestion: {item['q']}\nAnswer:"
    ec = e4.encode(tok, dev, pre, item["ctx"], post, item["start"], item["gold"])
    if ec is None:
        return []
    tgt = item["gold_ft"]
    clean_p, c_arg, ch = e4.target_prob(model, ec, tgt, L, True)
    if c_arg != tgt:
        return []
    span = ec.evidence_positions

    per_method: Dict[str, Dict[str, Any]] = {}
    for method in METHODS:
        es = e4.encode(tok, dev, pre, item[f"corrupt_{method}"], post, item["start"], item[f"distr_{method}"])
        if es is None or es.prompt_len != ec.prompt_len or es.evidence_positions != span:
            continue
        scrub_p, s_arg, sh = e4.target_prob(model, es, tgt, L, True)
        harm = clean_p - scrub_p
        if harm < 0.20:
            continue
        cut, rs, as_, ra, aa = locate_cut(
            model=model, L=L, ec=ec, es=es, ch=ch, sh=sh, tgt=tgt,
            clean_p=clean_p, scrub_p=scrub_p, harm=harm, span=span, max_cut=max_cut,
        )
        per_method[method] = {
            "es": es,
            "sh": sh,
            "scrub_p": scrub_p,
            "harm": harm,
            "cut": cut,
            "native_restore": rs,
            "native_ablate": as_,
            "native_dual_min": dual_min(rs, as_),
            "native_argmax_res_correct": bool(ra == tgt) if ra is not None else False,
            "native_argmax_abl_flipped": bool(aa != tgt) if aa is not None else False,
            "native_qualifies": bool(cut),
        }

    all_three_methods_valid = set(per_method.keys()) == set(METHODS)
    all_three_methods_cut_found = all_three_methods_valid and all(bool(per_method[m]["cut"]) for m in METHODS)
    usable_methods_n = len(per_method)

    rows: List[Dict[str, Any]] = []
    for method_from in per_method.keys():
        src = per_method[method_from]
        if not src["cut"]:
            continue

        common = {
            "n_ev": len(span),
            "usable_methods_n": usable_methods_n,
            "all_three_methods_valid": all_three_methods_valid,
            "all_three_methods_cut_found": all_three_methods_cut_found,
            "method_from": method_from,
            "cut_size_from": len(src["cut"]),
            "cut_positions_from_json": json.dumps(src["cut"]),
            "reference_restore": src["native_restore"],
            "reference_ablate": src["native_ablate"],
            "reference_dual_min": src["native_dual_min"],
            "reference_argmax_res_correct": src["native_argmax_res_correct"],
            "reference_argmax_abl_flipped": src["native_argmax_abl_flipped"],
            "reference_qualifies": src["native_qualifies"],
            "native_restore_from": src["native_restore"],
            "native_ablate_from": src["native_ablate"],
        }

        rows.append({
            **common,
            "method_to": method_from,
            "is_self_condition": True,
            "is_primary_pair": False,
            "eval_restore": src["native_restore"],
            "eval_ablate": src["native_ablate"],
            "eval_dual_min": src["native_dual_min"],
            "eval_argmax_res_correct": src["native_argmax_res_correct"],
            "eval_argmax_abl_flipped": src["native_argmax_abl_flipped"],
            "eval_qualifies": src["native_qualifies"],
            "transfer_restore": src["native_restore"],
            "transfer_ablate": src["native_ablate"],
            "transfer_qual": src["native_qualifies"],
            "dest_has_native_cut": bool(src["cut"]),
            "same_positions_as_dest_native": True,
        })

        for method_to in per_method.keys():
            if method_to == method_from:
                continue
            dst = per_method[method_to]
            rs, as_, ra, aa = e4.sc(
                model, L, ec, dst["es"], ch, dst["sh"], src["cut"], tgt,
                clean_p, dst["scrub_p"], dst["harm"],
            )
            transfer_qual = bool(e4.qual(rs, as_, ra, aa, tgt))
            rows.append({
                **common,
                "method_to": method_to,
                "is_self_condition": False,
                "is_primary_pair": (method_from, method_to) == PRIMARY_PAIR,
                "eval_restore": rs,
                "eval_ablate": as_,
                "eval_dual_min": dual_min(rs, as_),
                "eval_argmax_res_correct": bool(ra == tgt),
                "eval_argmax_abl_flipped": bool(aa != tgt),
                "eval_qualifies": transfer_qual,
                "transfer_restore": rs,
                "transfer_ablate": as_,
                "transfer_qual": transfer_qual,
                "dest_has_native_cut": bool(dst["cut"]),
                "same_positions_as_dest_native": bool(dst["cut"]) and dst["cut"] == src["cut"],
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--shards", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--n-items", type=int, default=400)
    ap.add_argument("--max-valid", type=int, default=40, help="cap on items with >=1 usable method per shard")
    ap.add_argument("--layer-label", default="half")
    ap.add_argument("--max-cut", type=int, default=6)
    ap.add_argument("--tag", default="panelC_xfer")
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    spec = ce.MODEL_SPECS[args.model_key]
    print(f"[panelC_xfer] loading {spec['model_id']} ...", flush=True)
    model, tok = ce.load_model_and_tokenizer(str(spec["model_id"]))
    dev = ce.model_input_device(model)
    L = ce.resolve_layer_index(len(ce.resolve_decoder_layers(model)), args.layer_label)

    all_rows: List[Dict[str, Any]] = []
    try:
        for shard in args.shards:
            items = build_items(tok, args.n_items, shard)
            print(f"[panelC_xfer] shard{shard}: {len(items)} items built", flush=True)
            n_valid = 0
            for i, item in enumerate(items):
                if n_valid >= args.max_valid:
                    break
                rows = evaluate_item_crosstransfer(model=model, tok=tok, dev=dev, L=L, item=item, max_cut=args.max_cut)
                if rows:
                    n_valid += 1
                    for r in rows:
                        r["model_key"] = args.model_key
                        r["shard"] = shard
                        r["item_idx"] = i
                    all_rows.extend(rows)
                if (i + 1) % 20 == 0:
                    print(f"    ... {i+1}/{len(items)} (items with >=1 transferable pair={n_valid})", flush=True)
    finally:
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(all_rows)
    out_path = ws / "custom_outputs" / f"{args.tag}_{args.model_key}_cases.csv"
    df.to_csv(out_path, index=False)

    summary: Dict[str, Any] = {"model_key": args.model_key, "n_rows": int(len(df))}
    if len(df):
        for (mf, mt), g in df.groupby(["method_from", "method_to"]):
            summary[f"{mf}_to_{mt}"] = {
                "n_pairs": int(len(g)),
                "transfer_qual_rate": float(g["eval_qualifies"].mean()),
                "mean_transfer_restore": float(g["eval_restore"].mean()),
                "mean_transfer_ablate": float(g["eval_ablate"].mean()),
                "mean_transfer_dual_min": float(g["eval_dual_min"].mean()),
            }
    (ws / "custom_outputs" / f"{args.tag}_{args.model_key}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[panelC_xfer] wrote {out_path}")
    print(f"[panelC_xfer] {json.dumps(summary, indent=2)}")
    print("[panelC_xfer] Copy custom_outputs/panelC_xfer_*_cases.csv back and extend "
          "viz/panelC_corruption_robustness.py with a 3rd sub-panel (primary pair = "
          f"{PRIMARY_PAIR[0]} -> {PRIMARY_PAIR[1]}).")


if __name__ == "__main__":
    main()
