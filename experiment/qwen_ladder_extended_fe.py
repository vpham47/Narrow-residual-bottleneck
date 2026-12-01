#!/usr/bin/env python3
"""This project -- E2: within-prompt FE on the EXTENDED Qwen2.5 ladder (ranks 1-120).

Combines the original per-scale CSVs (ranks 1-60, tags phase2_/phase3_) with the new
extension CSVs (ranks 61-120, tag phase2ext_, produced by run_e2_qwen_extend.sh) and
recomputes the SAME within-prompt fixed-effect estimator (ladder_fe_lib.within_prompt_fe,
identical to stats_rigor.within_prompt_fe / gemma_fe.py / llama_fe.py / olmo_fe.py) on the
combined, ~doubled prompt pool -- a tighter, more decisive version of the paper's own
headline Qwen2.5 estimand, using only the four already-downloaded Qwen2.5 checkpoints
(no new models).

NO GPU NEEDED for this script itself: pure re-analysis, once run_e2_qwen_extend.sh has
produced the new-rank CSVs.
"""
from __future__ import annotations

import json
import os

import pandas as pd

import ladder_fe_lib as lib

WS = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(WS, "custom_outputs")
ANALYSIS = os.path.join(WS, "analysis")

# (old_tag, scale, pack) -- new-rank files always use tag "phase2ext" regardless of scale.
CELLS = [
    ("phase2", 1.5, "pack_a"), ("phase2", 1.5, "pack_b"),
    ("phase2", 3.0, "pack_a"), ("phase2", 3.0, "pack_b"),
    ("phase2", 7.0, "pack_a"), ("phase2", 7.0, "pack_b"),
    ("phase3", 14.0, "pack_a"), ("phase3", 14.0, "pack_b"),
]
MODEL_KEY_BY_SCALE = {1.5: "qwen_instruct_1_5b", 3.0: "qwen_instruct_3b",
                      7.0: "qwen_instruct_7b", 14.0: "qwen_instruct_14b"}
NEW_TAG = "phase2ext"

ORIGINAL_QWEN_HEADLINE = dict(beta_per_doubling=-0.4023, cluster_robust_se=0.132, t=-3.048,
                              p_value=0.00272, n_obs=380, n_matched_prompts=153)


def load_combined() -> tuple[list, list, list]:
    frames = []
    missing = []
    available_scales = set()
    for old_tag, scale, pack in CELLS:
        mk = MODEL_KEY_BY_SCALE[scale]
        old_fp = os.path.join(OUT, f"{old_tag}_{mk}_{pack}_cases.csv")
        new_fp = os.path.join(OUT, f"{NEW_TAG}_{mk}_{pack}_cases.csv")
        parts = []
        for fp in (old_fp, new_fp):
            if os.path.exists(fp):
                parts.append(pd.read_csv(fp))
            else:
                missing.append(os.path.basename(fp))
        if not parts:
            continue
        d = pd.concat(parts, ignore_index=True)
        v = d[(d["valid_case"] == True) & (d["cut_found"] == True)].copy()
        v["scale"] = scale
        v["pack"] = pack
        available_scales.add(scale)
        frames.append(v[["prompt_id", "scale", "pack", "pos_min_cut_size", "clean_correct"]])
    return frames, sorted(available_scales), missing


def main() -> None:
    os.makedirs(ANALYSIS, exist_ok=True)
    frames, available_scales, missing = load_combined()
    fe = lib.within_prompt_fe(frames)
    naive = lib.naive_cell_means(frames)

    verdict = None
    if "beta_per_doubling" in fe:
        same_sign = (fe["beta_per_doubling"] < 0) == (ORIGINAL_QWEN_HEADLINE["beta_per_doubling"] < 0)
        sig = fe.get("p_value") is not None and fe["p_value"] < 0.05
        power_ratio = fe["n_matched_prompts"] / ORIGINAL_QWEN_HEADLINE["n_matched_prompts"]
        verdict = (
            f"Extended Qwen2.5 ladder (combined ranks 1-120, ~2x the original pool): slope="
            f"{fe['beta_per_doubling']}/doubling (SE={fe['cluster_robust_se']}, t={fe['t']}, "
            f"p={fe['p_value']}, n_obs={fe['n_obs']}, n_clusters={fe['n_matched_prompts']}). "
            f"Original headline (ranks 1-60): {ORIGINAL_QWEN_HEADLINE['beta_per_doubling']}/doubling "
            f"(p={ORIGINAL_QWEN_HEADLINE['p_value']}, n_clusters={ORIGINAL_QWEN_HEADLINE['n_matched_prompts']}). "
            f"{'SAME SIGN' if same_sign else 'SIGN FLIPS'}, "
            f"{'still significant' if sig else 'NOT significant'} at p<0.05, with "
            f"{power_ratio:.2f}x the original matched-prompt count."
        )

    result = {
        "scales_available": available_scales, "missing_files": missing,
        "within_prompt_fe_extended": fe, "naive_cell_means_extended": naive,
        "original_qwen_headline": ORIGINAL_QWEN_HEADLINE, "verdict": verdict,
    }
    print(json.dumps(result, indent=2))
    if missing:
        print(f"\n[qwen_ladder_extended_fe] some expected files not found yet: {missing}")
        print("[qwen_ladder_extended_fe] run run_e2_qwen_extend.sh first for the new-rank cells.")

    with open(os.path.join(ANALYSIS, "qwen_ladder_extended_fe.json"), "w") as f:
        json.dump(result, f, indent=2)
    md = [
        "# E2 - Extended Qwen2.5 Ladder (ranks 1-120, within-prompt fixed effect)\n",
        f"Scales available: {available_scales}B. Missing source files: {missing or 'none'}.\n",
        "Combines the original ranks-1-60 CSVs with new ranks-61-120 CSVs (same 4 already-"
        "downloaded Qwen2.5 checkpoints, no new models) for a tighter, more decisive version "
        "of the paper's headline within-prompt FE estimand.\n",
        "## Within-prompt fixed effect (extended, ~2x pool)\n",
        "```", json.dumps(fe, indent=2), "```",
        "\n## Naive per-scale mean cut size (extended)\n",
        "```", json.dumps(naive, indent=2), "```",
        "\n## Verdict\n", verdict or "_Not enough data yet -- run run_e2_qwen_extend.sh._",
    ]
    with open(os.path.join(ANALYSIS, "qwen_ladder_extended_fe.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\nwrote analysis/qwen_ladder_extended_fe.json")
    print("wrote analysis/qwen_ladder_extended_fe.md")


if __name__ == "__main__":
    main()
