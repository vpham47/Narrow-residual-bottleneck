"""Figure 2, Panel E -- merge the held-out replication into a comparison against
the original primary cells. Run this AFTER run_fig2_panelE_heldout.sh has finished
on the HPC and its custom_outputs/fig2eheldout_*_cases.csv files are copied back
here. CPU-only, no GPU needed for this step.

Usage:
    python fig2_panelE_merge.py --workspace .

Writes into fig2_outputs/:
    panelE_percase.csv           per-case rows, source in {"Original primary cells",
                                  "Held-out replication (ranks 121-180)"}
    panelE_summary_stats.json    found-rate + null-rate bootstrap CIs for each side,
                                  plus a bootstrap CI on the DIFFERENCE between them
                                  (the actual "does the held-out sample replicate"
                                  test -- an interval straddling 0 is the good outcome)
    panelE_sketch.png
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fig2_reanalysis import RNG_SEED, bootstrap_mean_ci, wilson_ci  # reuse the same stats helpers

ORIGINAL_FILES = {
    ("Qwen2.5-7B", "pack_a"): "phase2_qwen_instruct_7b_pack_a_cases.csv",
    ("Qwen2.5-7B", "pack_b"): "phase2_qwen_instruct_7b_pack_b_cases.csv",
    ("Qwen2.5-14B", "pack_a"): "phase3_qwen_instruct_14b_pack_a_cases.csv",
    ("Qwen2.5-14B", "pack_b"): "phase3_qwen_instruct_14b_pack_b_cases.csv",
    ("Gemma2-9B", "pack_a"): "phase3_gemma2_it_9b_pack_a_cases.csv",
}
HELDOUT_FILES = {
    ("Qwen2.5-7B", "pack_a"): "fig2eheldout_qwen_instruct_7b_pack_a_cases.csv",
    ("Qwen2.5-7B", "pack_b"): "fig2eheldout_qwen_instruct_7b_pack_b_cases.csv",
    ("Qwen2.5-14B", "pack_a"): "fig2eheldout_qwen_instruct_14b_pack_a_cases.csv",
    ("Qwen2.5-14B", "pack_b"): "fig2eheldout_qwen_instruct_14b_pack_b_cases.csv",
    ("Gemma2-9B", "pack_a"): "fig2eheldout_gemma2_it_9b_pack_a_cases.csv",
}


def load_rows(ws: Path, files: Dict, source_label: str) -> List[Dict]:
    rows: List[Dict] = []
    for (model, pack), fname in files.items():
        fp = ws / "custom_outputs" / fname
        if not fp.exists():
            print(f"[panelE] MISSING {fp} -- skipping ({source_label})")
            continue
        df = pd.read_csv(fp)
        df = df[df["valid_case"] == True]  # noqa: E712
        for _, r in df.iterrows():
            found = bool(r["cut_found"])
            rows.append({
                "source": source_label, "model_key": model, "group": pack,
                "prompt_id": r.get("prompt_id"), "cut_found": found,
                "cut_size": r.get("pos_min_cut_size", np.nan),
                "null_primary": float(r["null_relevant_qualify_rate"]) if found else np.nan,
                "null_strict": float(r["null_qualify_rate"]) if found else np.nan,
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=".")
    ap.add_argument("--out", default="fig2_outputs")
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    out = (ws / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED + 1)

    orig_label = "Original primary cells (ranks 1-60)"
    held_label = "Held-out replication (ranks 121-180)"
    rows = load_rows(ws, ORIGINAL_FILES, orig_label) + load_rows(ws, HELDOUT_FILES, held_label)
    if not any(r["source"] == held_label for r in rows):
        print("\n[panelE] No held-out rows found. Run run_fig2_panelE_heldout.sh on the HPC first,")
        print("         then copy custom_outputs/fig2eheldout_*_cases.csv back here.")
        return

    df_all = pd.DataFrame(rows)
    df_all.to_csv(out / "panelE_percase.csv", index=False)
    print(f"[panelE] wrote {len(df_all)} per-case rows -> panelE_percase.csv")

    summary = {}
    null_by_source = {}
    for source, g in df_all.groupby("source"):
        n_valid = len(g)
        n_found = int(g["cut_found"].sum())
        lo, hi = wilson_ci(n_found, n_valid)
        found_vals = g.loc[g["cut_found"], "null_primary"].to_numpy(dtype=float)
        m, blo, bhi = bootstrap_mean_ci(found_vals, rng)
        summary[source] = {
            "n_valid": n_valid, "n_found": n_found,
            "found_rate": n_found / n_valid if n_valid else math.nan,
            "found_rate_wilson_ci": [lo, hi],
            "null_primary_mean": m, "null_primary_boot_ci": [blo, bhi],
        }
        null_by_source[source] = found_vals

    # The actual replication test: bootstrap CI on (held-out null mean) - (original null mean).
    if orig_label in null_by_source and held_label in null_by_source:
        a = null_by_source[orig_label]
        b = null_by_source[held_label]
        diffs = np.empty(5000)
        for i in range(5000):
            sa = rng.choice(a, size=len(a), replace=True)
            sb = rng.choice(b, size=len(b), replace=True)
            diffs[i] = sb.mean() - sa.mean()
        summary["replication_gap_heldout_minus_original"] = {
            "point_estimate": float(b.mean() - a.mean()),
            "boot_ci_95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "interpretation": "CI straddling 0 means the held-out sample's null rate is "
                               "statistically indistinguishable from the original cells'.",
        }
    (out / "panelE_summary_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[panelE] wrote panelE_summary_stats.json")

    found_df = df_all[df_all["cut_found"]].copy()
    fig, ax = plt.subplots(figsize=(7, 5))
    rng_jit = np.random.default_rng(2)
    colors = {orig_label: "#2a78d6", held_label: "#eda100"}
    for i, src in enumerate([orig_label, held_label]):
        vals = found_df.loc[found_df["source"] == src, "null_primary"].to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        jitter = rng_jit.uniform(-0.15, 0.15, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=10, alpha=0.5, color=colors[src])
        ax.scatter([i], [1.0], marker="_", s=1200, color="black", linewidths=3, zorder=5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Original\n(ranks 1-60)", "Held-out\n(ranks 121-180)"])
    ax.set_ylabel("per-case null-draw qualify rate")
    ax.set_title("Panel E sketch: located cut (black bar, =1) vs. null (colored dots),\noriginal cells vs. never-touched held-out replication")
    fig.tight_layout()
    fig.savefig(out / "panelE_sketch.png", dpi=150)
    plt.close(fig)
    print("[panelE] wrote panelE_sketch.png")


if __name__ == "__main__":
    main()
