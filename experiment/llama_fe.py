#!/usr/bin/env python3
"""This project -- E2: third confound-free scaling ladder, Llama 3.x span (1B -> 3B -> 8B).

Closes the same gap as gemma_fe.py: "your capability-scaling law is estimated on a single
family -- is it a real law or a Qwen quirk?" (experiment_plan.md, Tier 1, E2). Built
because the Gemma2-27B point required int8 quantization (doesn't fit a single <=48GB GPU
in bf16) and its result looks like a quantization artifact, not a capability signal (see
gemma_fe.py's caveat). Every checkpoint in THIS ladder fits natively in bf16 on a single
48GB GPU -- 1B ~2-3GB, 3B ~6-7GB, 8B ~16-17GB -- so there is no quantization confound here
at all.

Note on family labeling: the 8B endpoint is `meta-llama/Llama-3.1-8B-Instruct`, a
different release generation than the 1B/3B (`Llama-3.2-*-Instruct`), since Llama-3.2's
text-only dense models top out at 3B. Same tokenizer + decoder architecture across all
three (3.2's 1B/3B are pruned+distilled from 3.1), so this is a legitimate single
capability ladder, just not a single "model_family" string in MODEL_SPECS (kept as
"Llama3.2" / "Llama3.1" there for honest provenance).

LAYER CORRECTION (2026-07-06): run_e2_llama.sh runs this ladder at --layer-label quarter,
NOT the paper's usual default "half". A first pass at half gave a backwards cut_found
pattern (1B 0.58-0.98 -> 3B 0.04-0.10 -> 8B 0.00-0.017) that made this script report 0
matched prompts. A layerband_cut.py sweep on all three scales found the dual-qualifying
cut concentrated in the first quarter of the network for 3B and 8B (cut_found ~0 from half
onward); 1B is shallow enough that half happened to still work. This means "half" is not
a universal site across every family/generation -- consistent with, and a sharper instance
of, the paper's existing layer-band claim (the neck lives in an early-to-middle band, not
one fixed depth fraction everywhere). custom_experiment.resolve_layer_index's new "quarter"
label matches layerband_cut.py's f=0.25 sweep point exactly for 16/28/32-layer models.

Statistics: ladder_fe_lib.within_prompt_fe -- identical estimator to gemma_fe.py / the
Qwen2.5 ladder (stats_rigor.within_prompt_fe): cut_size ~ log2(scale) + prompt fixed
effects, cluster-robust SE by prompt, plus the matched-pair narrowing-sign rate.

NO GPU NEEDED for this script itself: pure re-analysis of the llamaladder_* CSVs
produced by run_e2_llama.sh.
"""
from __future__ import annotations

import json
import os

import ladder_fe_lib as lib

WS = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(WS, "custom_outputs")
ANALYSIS = os.path.join(WS, "analysis")

SCALES = [
    ("llamaladder_llama32_it_1b_pack_a_cases.csv", 1.0, "pack_a"),
    ("llamaladder_llama32_it_1b_pack_b_cases.csv", 1.0, "pack_b"),
    ("llamaladder_llama32_it_3b_pack_a_cases.csv", 3.0, "pack_a"),
    ("llamaladder_llama32_it_3b_pack_b_cases.csv", 3.0, "pack_b"),
    ("llamaladder_llama31_it_8b_pack_a_cases.csv", 8.0, "pack_a"),
    ("llamaladder_llama31_it_8b_pack_b_cases.csv", 8.0, "pack_b"),
]

QWEN_REFERENCE = dict(beta_per_doubling=-0.4023, cluster_robust_se=0.132, t=-3.048,
                      p_value=0.00272, n_obs=380, n_matched_prompts=153)


def main():
    os.makedirs(ANALYSIS, exist_ok=True)
    frames, available_scales, missing = lib.load_cells(OUT, SCALES)
    fe = lib.within_prompt_fe(frames)
    naive = lib.naive_cell_means(frames)
    verdict = lib.build_verdict("Llama3.x (1B/3B/8B)", fe, available_scales, QWEN_REFERENCE)

    result = {
        "family": "Llama3.x (1B/3B=Llama-3.2, 8B=Llama-3.1)", "scales_available": available_scales,
        "cells_missing": missing, "within_prompt_fe": fe,
        "naive_cell_mean_cut_size_by_scale": naive,
        "qwen2_5_reference_estimand": QWEN_REFERENCE, "verdict": verdict,
    }

    print(json.dumps(result, indent=2))
    if missing:
        print(f"\n[llama_fe] PENDING cells (not yet run): {missing}")
        print("[llama_fe] run run_e2_llama.sh to produce them.")

    with open(os.path.join(ANALYSIS, "llama_fe.json"), "w") as f:
        json.dump(result, f, indent=2)

    md = ["# E2 - Llama 3.x Third Scaling Ladder (1B->3B->8B, within-prompt fixed effect)\n",
          f"Scales available: {available_scales}B. Missing cells: {missing or 'none'}.\n",
          "No quantization used anywhere in this ladder (all three checkpoints fit bf16 "
          "natively on a single <=48GB GPU) -- unlike the Gemma2-27B cell, this slope has "
          "no quantization confound to argue about.\n",
          "## Within-prompt fixed effect: cut_size ~ log2(scale) + prompt FE\n",
          "```", json.dumps(fe, indent=2), "```",
          "\n## Naive (NOT confound-free) per-scale mean cut size\n",
          "_Caveat: report alongside the FE, not instead of it -- "
          "see analysis/qwen_ladder_artifact_investigation.md for why the naive "
          "cross-scale mean is a known selection-artifact trap at the weak end._\n",
          "```", json.dumps(naive, indent=2), "```",
          "\n## Verdict\n", verdict or "_Not enough data yet -- run run_e2_llama.sh._"]
    with open(os.path.join(ANALYSIS, "llama_fe.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\nwrote analysis/llama_fe.json")
    print("wrote analysis/llama_fe.md")


if __name__ == "__main__":
    main()
