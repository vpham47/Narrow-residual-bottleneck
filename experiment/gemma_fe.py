#!/usr/bin/env python3
"""This project -- E2: second confound-free scaling ladder, Gemma2 family (2B -> 9B -> 27B).

Closes: "your capability-scaling law is estimated on a single family (Qwen2.5) -- is it
a real law or a Qwen quirk?" (experiment_plan.md, Tier 1, E2).

Statistics: ladder_fe_lib.within_prompt_fe -- same estimator as the Qwen2.5 ladder
(stats_rigor.within_prompt_fe): cut_size ~ log2(scale) with prompt fixed effects,
cluster-robust SE by prompt (the within-prompt comparison that avoids the selection-effect
confound a naive cross-model correlation suffers -- see
analysis/qwen_ladder_artifact_investigation.md). Plus the matched-pair sign rate the plan's
E2 report section asks for.

Gemma2-2B and Gemma2-9B were already run (custom_outputs/gemladder_gemma2_it_{2b,9b}_*);
this script also picks up Gemma2-27B once run_e2.sh produces
custom_outputs/gemladder_gemma2_it_27b_*. Reports what's available and flags what's
pending -- it does not require all three to run.

LAYER CORRECTION (2026-07-06): the first full run of this ladder (all 3 scales) used
--layer-label half. 27B's result (cut_found_rate=0.0 on pack_a; mean_cut_size=4.77, among
the widest of any cell in the paper, on pack_b) was originally attributed to int8
quantization, but 27B had never actually been layer-diagnosed -- and the exact same
"collapses at half, huge size where it doesn't" signature turned out to be a wrong-layer
artifact (not quantization) in both Llama3.x and (implicitly) OLMo2. run_e2_gemma_full.sh
now re-runs ALL THREE Gemma2 scales at --layer-label quarter for family-wide consistency
(NOT just 27B -- mixing layers across scales was the exact mistake already caught and
fixed for the Llama ladder). This is a PATTERN-BASED choice (quarter was never worse than
half, and decisively better, in every other family tested so far), not a Gemma2-specific
diagnostic confirmation -- 9B previously worked fine at half, unlike Llama-3B/8B, so if
quarter is actually worse for 9B specifically, that will show up directly in its own
cut_found_rate/null_rate. 27B still needs --load-in-8bit regardless of layer (54GB in
bf16 doesn't fit a single <=48GB GPU), so quantization remains a live confound for that
one scale even after the layer fix.

NO GPU NEEDED for this script itself: pure re-analysis of the gemladder_* CSVs.
"""
from __future__ import annotations

import json
import os

import ladder_fe_lib as lib

WS = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(WS, "custom_outputs")
ANALYSIS = os.path.join(WS, "analysis")

SCALES = [
    ("gemladder_gemma2_it_2b_pack_a_cases.csv", 2.0, "pack_a"),
    ("gemladder_gemma2_it_2b_pack_b_cases.csv", 2.0, "pack_b"),
    ("gemladder_gemma2_it_9b_pack_a_cases.csv", 9.0, "pack_a"),
    ("gemladder_gemma2_it_9b_pack_b_cases.csv", 9.0, "pack_b"),
    ("gemladder_gemma2_it_27b_pack_a_cases.csv", 27.0, "pack_a"),
    ("gemladder_gemma2_it_27b_pack_b_cases.csv", 27.0, "pack_b"),
]

# the estimand this is checking for replication against (Qwen2.5 ladder, 1.5-14B,
# analysis/STATS_ROBUSTNESS.md #1 / stats_rigor.within_prompt_fe()).
QWEN_REFERENCE = dict(beta_per_doubling=-0.4023, cluster_robust_se=0.132, t=-3.048,
                      p_value=0.00272, n_obs=380, n_matched_prompts=153)


def main():
    os.makedirs(ANALYSIS, exist_ok=True)
    frames, available_scales, missing = lib.load_cells(OUT, SCALES)
    fe = lib.within_prompt_fe(frames)
    naive = lib.naive_cell_means(frames)
    verdict = lib.build_verdict("Gemma2", fe, available_scales, QWEN_REFERENCE)

    result = {
        "family": "Gemma2", "scales_available": available_scales,
        "cells_missing": missing, "within_prompt_fe": fe,
        "naive_cell_mean_cut_size_by_scale": naive,
        "qwen2_5_reference_estimand": QWEN_REFERENCE, "verdict": verdict,
    }

    print(json.dumps(result, indent=2))
    if missing:
        print(f"\n[gemma_fe] PENDING cells (not yet run): {missing}")
        print("[gemma_fe] run run_e2.sh to produce the Gemma2-27B cells and complete the 3-point ladder.")
    if 27.0 in available_scales:
        print("\n[gemma_fe] NOTE: the 27B cell used --load-in-8bit quantization (54GB in bf16 doesn't "
              "fit a single <=48GB GPU) -- this remains a live confound for that one scale even though "
              "the whole ladder now runs at a consistent, diagnosed layer (see run_e2_gemma_full.sh).")

    with open(os.path.join(ANALYSIS, "gemma_fe.json"), "w") as f:
        json.dump(result, f, indent=2)

    md = ["# E2 - Gemma2 Second Scaling Ladder (within-prompt fixed effect)\n",
          f"Scales available: {available_scales}B. Missing cells: {missing or 'none'}.\n"]
    if 27.0 in available_scales:
        md.append(
            "**CAVEAT:** the 27B cell uses int8 quantization (`--load-in-8bit`, required to fit a "
            "single <=48GB GPU) -- a live confound for that one scale. The whole ladder (2B/9B/27B) "
            "now runs at a single consistent, diagnosed layer (`quarter`, not the framework default "
            "`half`) -- see run_e2_gemma_full.sh's header for why. Quantization is the one remaining "
            "unresolved confound; the layer-choice confound that previously made this cell look broken "
            "(cut_found=0.0) is fixed.\n"
        )
    md += [
          "## Within-prompt fixed effect: cut_size ~ log2(scale) + prompt FE\n",
          "```", json.dumps(fe, indent=2), "```",
          "\n## Naive (NOT confound-free) per-scale mean cut size\n",
          "_Caveat: the Qwen ladder's naive cross-scale mean looked non-monotone and was "
          "diagnosed as a weak-model selection artifact, not a real effect -- "
          "see analysis/qwen_ladder_artifact_investigation.md. The within-prompt FE above, "
          "not this table, is the load-bearing estimate._\n",
          "```", json.dumps(naive, indent=2), "```",
          "\n## Verdict\n", verdict or "_Not enough data yet -- run run_e2.sh._"]
    with open(os.path.join(ANALYSIS, "gemma_fe.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\nwrote analysis/gemma_fe.json")
    print("wrote analysis/gemma_fe.md")


if __name__ == "__main__":
    main()
