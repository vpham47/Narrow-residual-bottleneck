#!/usr/bin/env python3
"""This project -- E2 (fourth ladder, hypothesis test): OLMo2 span (7B -> 13B).

Tests the distillation hypothesis raised by the Gemma2/Llama3.x non-replications: both of
those families build their smaller checkpoints via knowledge distillation and/or structured
pruning FROM a fixed larger teacher (Gemma2: 2B/9B distilled from 27B; Llama-3.2: 1B/3B
pruned+distilled from Llama-3.1-8B/70B) -- a fundamentally different training objective
("approximate a bigger model's output distribution") than training each size independently.
Qwen2.5 (where the law replicates cleanly, beta=-0.40/doubling, p=0.0027) has no documented
cross-size distillation -- each size is independently pretrained with its own scaling-law-
derived hyperparameters.

OLMo2 is the cleanest available third test: Allen AI's explicit design principle is fully
open, independent, from-scratch pretraining at every size, no distillation. If the law
narrows here too, that's real support for "independently-trained ladders narrow, distilled
ones don't." If it doesn't, the hypothesis needs revision.

Restricted to families OLMo2 can actually solve under this prompt format (mode_pick,
route_pick -- see analysis/site_audit_results.md Finding 2: OLMo2's exclusion from the
all-families runs was a capability/format artifact, not a missing mechanism). Both
model runs in run_e2_olmo.sh pass --families mode_pick route_pick for this reason.

Statistics: ladder_fe_lib.within_prompt_fe -- identical estimator to gemma_fe.py /
llama_fe.py / the Qwen2.5 ladder.

NO GPU NEEDED for this script itself: pure re-analysis of the olmoladder_* CSVs produced
by run_e2_olmo.sh.
"""
from __future__ import annotations

import json
import os

import ladder_fe_lib as lib

WS = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(WS, "custom_outputs")
ANALYSIS = os.path.join(WS, "analysis")

SCALES = [
    ("olmoladder_olmo2_it_7b_pack_a_cases.csv", 7.0, "pack_a"),
    ("olmoladder_olmo2_it_7b_pack_b_cases.csv", 7.0, "pack_b"),
    ("olmoladder_olmo2_it_13b_pack_a_cases.csv", 13.0, "pack_a"),
    ("olmoladder_olmo2_it_13b_pack_b_cases.csv", 13.0, "pack_b"),
]

QWEN_REFERENCE = dict(beta_per_doubling=-0.4023, cluster_robust_se=0.132, t=-3.048,
                      p_value=0.00272, n_obs=380, n_matched_prompts=153)
DISTILLED_LADDERS_REFERENCE = {
    "Gemma2 (2B/9B distilled from 27B teacher)": dict(beta_per_doubling=0.2912, p_value=0.07805),
    "Llama3.x (1B/3B pruned+distilled from 3.1-8B/70B teacher)": dict(beta_per_doubling=0.5785, p_value=0.003261),
}


def main():
    os.makedirs(ANALYSIS, exist_ok=True)
    frames, available_scales, missing = lib.load_cells(OUT, SCALES)
    fe = lib.within_prompt_fe(frames)
    naive = lib.naive_cell_means(frames)
    verdict = lib.build_verdict("OLMo2 (7B/13B, independently pretrained, no distillation)",
                                fe, available_scales, QWEN_REFERENCE)

    result = {
        "family": "OLMo2 (7B/13B, from-scratch, no cross-size distillation)",
        "scales_available": available_scales, "cells_missing": missing,
        "within_prompt_fe": fe, "naive_cell_mean_cut_size_by_scale": naive,
        "qwen2_5_reference_estimand": QWEN_REFERENCE,
        "distilled_ladders_reference": DISTILLED_LADDERS_REFERENCE,
        "verdict": verdict,
    }

    print(json.dumps(result, indent=2))
    if missing:
        print(f"\n[olmo_fe] PENDING cells (not yet run): {missing}")
        print("[olmo_fe] run run_e2_olmo.sh to produce them.")

    hyp = None
    if "beta_per_doubling" in fe:
        narrows = fe["beta_per_doubling"] < 0
        hyp = (
            "SUPPORTS the distillation hypothesis: OLMo2 (independently trained, like Qwen2.5) "
            "also narrows with capability, while the two distilled/pruned-from-teacher families "
            "(Gemma2, Llama3.x) do not. Training methodology, not family identity per se, may be "
            "the real moderator of claim 4." if narrows else
            "DOES NOT support the distillation hypothesis as a full explanation: OLMo2 is "
            "independently trained (like Qwen2.5) but still fails to narrow, same as the "
            "distilled families. The Qwen2.5-specific result needs a different explanation, or "
            "the training-methodology story is incomplete."
        )
        print("\n[olmo_fe] HYPOTHESIS CHECK: " + hyp)

    with open(os.path.join(ANALYSIS, "olmo_fe.json"), "w") as f:
        json.dump(result, f, indent=2)

    md = ["# E2 - OLMo2 Fourth Scaling Ladder (distillation-hypothesis test)\n",
          f"Scales available: {available_scales}B. Missing cells: {missing or 'none'}.\n",
          "Tests whether the capability-scaling law (claim 4) depends on training methodology: "
          "Qwen2.5 (independently pretrained per size, law replicates) vs. Gemma2 and "
          "Llama3.x (smaller checkpoints distilled/pruned from a fixed larger teacher, law "
          "does not replicate / reverses). OLMo2 is independently pretrained at every size "
          "with no cross-size distillation (Allen AI's explicit design principle) -- a third "
          "test of whether TRAINING METHOD, not family identity, is the real moderator.\n",
          "## Within-prompt fixed effect: cut_size ~ log2(scale) + prompt FE\n",
          "```", json.dumps(fe, indent=2), "```",
          "\n## Naive (NOT confound-free) per-scale mean cut size\n",
          "```", json.dumps(naive, indent=2), "```",
          "\n## Reference estimands\n",
          "```", json.dumps({"Qwen2.5 (independent)": QWEN_REFERENCE,
                             **DISTILLED_LADDERS_REFERENCE}, indent=2), "```",
          "\n## Verdict\n", verdict or "_Not enough data yet -- run run_e2_olmo.sh._",
          "\n## Hypothesis check\n", hyp or "_Not enough data yet._"]
    with open(os.path.join(ANALYSIS, "olmo_fe.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\nwrote analysis/olmo_fe.json")
    print("wrote analysis/olmo_fe.md")


if __name__ == "__main__":
    main()
