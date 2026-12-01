"""Phase 1 diagnostic for This project repair plan.

Measures per-(model, family, pack) clean accuracy, scrubbed accuracy, and the
fraction of cases that are "valid" (clean-correct AND scrub does measurable
harm) -- i.e. the valid_case_rate that feeds the cut search. This sizes the
power-leak fix (Gate G1: clean_accuracy >= 0.8, valid_case_rate >= 0.6).

It deliberately reuses the existing custom_experiment.py primitives so the
numbers match what the cut search would see. No patching / cut search here --
this is the cheap accuracy precheck only.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch

import custom_experiment as ce


def evaluate_model_cell(
    *,
    model,
    tokenizer,
    rows: List[Dict[str, Any]],
    harm_threshold: float = 0.20,
) -> List[Dict[str, Any]]:
    label_token_ids = ce.resolve_single_token_ids(tokenizer, ce.LABELS)
    out: List[Dict[str, Any]] = []
    for row in rows:
        bundle = ce.build_case_bundle(
            model=model,
            tokenizer=tokenizer,
            label_token_ids=label_token_ids,
            row=row,
            layer_labels=["half"],
        )
        correct = str(row["correct_label"])
        clean_prob = float(bundle.clean_probs[correct])
        scrub_prob = float(bundle.scrubbed_probs[correct])
        harm = clean_prob - scrub_prob
        clean_correct = bundle.clean_argmax == correct
        valid = bool(clean_correct and harm >= harm_threshold)
        out.append(
            {
                "prompt_family": str(row["prompt_family"]),
                "lexical_pack": str(row["lexical_pack"]),
                "clean_correct": bool(clean_correct),
                "scrubbed_correct": bool(bundle.scrubbed_argmax == correct),
                "clean_correct_prob": clean_prob,
                "scrubbed_correct_prob": scrub_prob,
                "harm": harm,
                "valid_case": valid,
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model-keys", nargs="+", default=["qwen_instruct_1_5b", "qwen_instruct_3b"])
    ap.add_argument("--max-examples", type=int, default=6)
    ap.add_argument("--out", default="custom_outputs/phase1_accuracy_diagnostic.csv")
    args = ap.parse_args()

    workspace = Path(args.workspace).resolve()
    rows = ce.jsonl_load(workspace / "prompts.jsonl")
    ranks = set(range(1, args.max_examples + 1))
    rows = [r for r in rows if int(r["example_rank"]) in ranks]

    all_records: List[Dict[str, Any]] = []
    for model_key in args.model_keys:
        spec = ce.MODEL_SPECS[model_key]
        print(f"[diagnostic] loading {spec['model_id']} ...", flush=True)
        model, tokenizer = ce.load_model_and_tokenizer(str(spec["model_id"]))
        try:
            recs = evaluate_model_cell(model=model, tokenizer=tokenizer, rows=rows)
            for r in recs:
                r["model_key"] = model_key
                r["parameter_scale"] = spec["parameter_scale"]
                r["model_family"] = spec["model_family"]
            all_records.extend(recs)
        finally:
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    df = pd.DataFrame(all_records)
    out_path = workspace / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    # cell-level summary
    summary = (
        df.groupby(["model_key", "parameter_scale", "lexical_pack", "prompt_family"])
        .agg(
            n=("clean_correct", "size"),
            clean_acc=("clean_correct", "mean"),
            scrub_acc=("scrubbed_correct", "mean"),
            mean_harm=("harm", "mean"),
            valid_rate=("valid_case", "mean"),
        )
        .reset_index()
    )
    cell = (
        df.groupby(["model_key", "lexical_pack"])
        .agg(
            n=("clean_correct", "size"),
            clean_acc=("clean_correct", "mean"),
            valid_rate=("valid_case", "mean"),
        )
        .reset_index()
    )
    print("\n=== Per family/pack ===")
    print(summary.to_string(index=False))
    print("\n=== Per model/pack (G1 target: clean_acc>=0.8, valid_rate>=0.6) ===")
    print(cell.to_string(index=False))
    summary.to_csv(workspace / "custom_outputs" / "phase1_cell_summary.csv", index=False)


if __name__ == "__main__":
    main()
