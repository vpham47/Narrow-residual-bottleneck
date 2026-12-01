"""Phase 1 powered group-cut runner for This project repair plan.

Runs the existing dual sufficient-and-necessary group-cut search (reused verbatim
from custom_experiment.evaluate_case_for_layer) on a powered, diversified prompt
set at a chosen model + pack, with an explicit accuracy precheck and per-cell
denominators. This produces the Gate-G1 evidence (clean_accuracy >= 0.8,
valid_case_rate >= 0.6, n_valid >= 150) and the narrow_cut_rate on adequate power
-- directly testing the skeptic's "all narrow cuts came from one 3B/pack_a cell"
concern.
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


def run_cell(
    *,
    model,
    tokenizer,
    rows: List[Dict[str, Any]],
    layer_label: str,
) -> pd.DataFrame:
    label_token_ids = ce.resolve_single_token_ids(tokenizer, ce.LABELS)
    case_records: List[Dict[str, Any]] = []
    for i, row in enumerate(rows):
        bundle = ce.build_case_bundle(
            model=model,
            tokenizer=tokenizer,
            label_token_ids=label_token_ids,
            row=row,
            layer_labels=[layer_label],
        )
        _subset_rows, case_summary = ce.evaluate_case_for_layer(
            model=model,
            label_token_ids=label_token_ids,
            bundle=bundle,
            layer_label=layer_label,
        )
        case_records.append(case_summary)
        if (i + 1) % 25 == 0:
            print(f"    ... {i + 1}/{len(rows)} cases", flush=True)
    return pd.DataFrame(case_records)


def summarize(df: pd.DataFrame) -> Dict[str, Any]:
    valid = df[df["valid_case"]]
    found = valid[valid["cut_found"]]
    return {
        "n_cases": int(len(df)),
        "n_valid": int(len(valid)),
        "clean_accuracy": float(df["clean_correct"].mean()) if len(df) else float("nan"),
        "valid_case_rate": float(df["valid_case"].mean()) if len(df) else float("nan"),
        "cut_found_rate": float(valid["cut_found"].mean()) if len(valid) else float("nan"),
        "narrow_cut_rate": float(valid["narrow_cut_case"].mean()) if len(valid) else float("nan"),
        "singleton_cut_rate": float(valid["singleton_cut_case"].mean()) if len(valid) else float("nan"),
        "mean_min_cut_size": float(found["min_cut_size"].mean()) if len(found) else float("nan"),
        "mean_best_joint_score": float(valid["best_joint_score"].mean()) if len(valid) else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--packs", nargs="+", default=["pack_a", "pack_b"])
    ap.add_argument("--max-examples", type=int, default=40)
    ap.add_argument("--layer-label", default="half")
    ap.add_argument("--tag", default="phase1")
    args = ap.parse_args()

    workspace = Path(args.workspace).resolve()
    rows_all = ce.jsonl_load(workspace / "prompts.jsonl")
    ranks = set(range(1, args.max_examples + 1))

    spec = ce.MODEL_SPECS[args.model_key]
    print(f"[powered-cut] loading {spec['model_id']} ...", flush=True)
    model, tokenizer = ce.load_model_and_tokenizer(str(spec["model_id"]))
    cell_summaries: Dict[str, Any] = {}
    try:
        for pack in args.packs:
            rows = [r for r in rows_all if int(r["example_rank"]) in ranks and str(r["lexical_pack"]) == pack]
            print(f"[powered-cut] {args.model_key} / {pack}: {len(rows)} prompts", flush=True)
            df = run_cell(model=model, tokenizer=tokenizer, rows=rows, layer_label=args.layer_label)
            df["model_key"] = args.model_key
            df["parameter_scale"] = spec["parameter_scale"]
            df["model_family"] = spec["model_family"]
            out_csv = workspace / "custom_outputs" / f"{args.tag}_{args.model_key}_{pack}_cases.csv"
            df.to_csv(out_csv, index=False)
            s = summarize(df)
            # per-family breakdown
            fam = (
                df.assign(valid=df["valid_case"])
                .groupby("prompt_family")
                .apply(lambda g: pd.Series(summarize(g)), include_groups=False)
                .to_dict(orient="index")
            )
            cell_summaries[pack] = {"overall": s, "by_family": fam}
            print(f"    [{pack}] {json.dumps(s)}", flush=True)
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_json = workspace / "custom_outputs" / f"{args.tag}_{args.model_key}_summary.json"
    out_json.write_text(json.dumps(cell_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[powered-cut] wrote {out_json}")
    for pack, payload in cell_summaries.items():
        s = payload["overall"]
        g1 = (s["clean_accuracy"] >= 0.8) and (s["valid_case_rate"] >= 0.6) and (s["n_valid"] >= 150)
        print(f"  G1[{args.model_key}/{pack}]: clean_acc={s['clean_accuracy']:.3f} "
              f"valid_rate={s['valid_case_rate']:.3f} n_valid={s['n_valid']} "
              f"narrow_cut_rate={s['narrow_cut_rate']:.3f} singleton={s['singleton_cut_rate']:.3f} "
              f"-> G1 {'PASS' if g1 else 'partial'}")


if __name__ == "__main__":
    main()
