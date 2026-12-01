"""Summarize the Pythia negative-control run for This project (claim-4 de-risking).

Reads the per-cell case CSVs written by phase2_finer_cut.py with --tag pythia_negctrl
(`pythia_negctrl_<model_key>_<pack>_cases.csv`), reproduces the SAME per-cell metrics
as phase4_figures.cell_summary, and computes the WITHIN-PYTHIA cut-size-vs-accuracy
Pearson r so it is directly comparable to the primary-cell r = -0.79.

Verdict logic (interpretation only — no thresholds that could "kill" claim 4, per
project guardrails: Pythia is a non-law-bearing negative-control family):
  - If Pythia has >=3 cells with a found cut and r_pythia <= 0 (narrows or flat with
    accuracy) => SUPPORTS the hardnull: our cut-width object moves opposite to / unlike
    Tigges's component-count object, so the sign clash is an object difference.
  - If Pythia is largely unsolved (cut_found ~0 across scales) => UNDERPOWERED cell:
    documented, does not bear on the law (claim 4 stands on the 7 capable families).
"""
from __future__ import annotations

import glob
import json
import math
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "custom_outputs")
TAG = "pythia_negctrl"

SCALE_NUM = {
    "pythia_1_4b": 1.4, "pythia_2_8b": 2.8, "pythia_6_9b": 6.9, "pythia_12b": 12.0,
}


def load_cells() -> pd.DataFrame:
    frames = []
    for path in sorted(glob.glob(os.path.join(OUT, f"{TAG}_*_cases.csv"))):
        base = os.path.basename(path)[len(TAG) + 1 : -len("_cases.csv")]
        # base = "<model_key>_<pack>"; model_key may contain underscores, pack is pack_a/pack_b
        mk, pack = base.rsplit("_pack_", 1)
        pack = "pack_" + pack
        df = pd.read_csv(path)
        df["model_key"] = mk
        df["pack"] = pack
        df["scale_num"] = SCALE_NUM.get(mk, np.nan)
        frames.append(df)
    if not frames:
        raise SystemExit(f"No {TAG}_*_cases.csv in {OUT}. Run run_pythia_negctrl.sh first.")
    return pd.concat(frames, ignore_index=True)


def cell_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (mk, pack), g in df.groupby(["model_key", "pack"]):
        valid = g[g["valid_case"]]
        found = valid[valid["cut_found"]]
        rows.append({
            "cell": f"{mk}/{pack}",
            "model_key": mk,
            "scale_num": float(g["scale_num"].iloc[0]),
            "clean_accuracy": float(g["clean_correct"].mean()) if len(g) else math.nan,
            "n_valid": int(len(valid)),
            "cut_found_rate": float(valid["cut_found"].mean()) if len(valid) else math.nan,
            "narrow_cut_rate": float(valid["narrow_cut_case"].mean()) if len(valid) else math.nan,
            "mean_cut_size": float(found["pos_min_cut_size"].mean()) if len(found) else math.nan,
            "null_relevant_qualify_rate": float(found["null_relevant_qualify_rate"].mean()) if len(found) else math.nan,
            "null_all_qualify_rate": float(found["null_qualify_rate"].mean()) if len(found) else math.nan,
        })
    return pd.DataFrame(rows).sort_values(["scale_num", "cell"]).reset_index(drop=True)


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def main() -> None:
    df = load_cells()
    summ = cell_summary(df)
    pd.set_option("display.width", 160)
    print("\n=== Pythia negative-control per-cell summary ===")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    cells_with_cut = summ[summ["mean_cut_size"].notna()]
    # cut-size-vs-accuracy r (the claim-4 object), within Pythia, across all cells with a cut
    r_size_acc = safe_pearson(
        cells_with_cut["clean_accuracy"].to_numpy(), cells_with_cut["mean_cut_size"].to_numpy()
    )
    # cut-size-vs-params r (Tigges's independent variable), for contrast
    r_size_params = safe_pearson(
        cells_with_cut["scale_num"].to_numpy(), cells_with_cut["mean_cut_size"].to_numpy()
    )

    overall = {
        "n_cells": int(len(summ)),
        "n_cells_with_cut": int(len(cells_with_cut)),
        "mean_clean_accuracy": float(summ["clean_accuracy"].mean()),
        "max_clean_accuracy": float(summ["clean_accuracy"].max()),
        "mean_cut_found_rate": float(summ["cut_found_rate"].mean(skipna=True)),
        "macro_true_cut_qualify": float(summ["cut_found_rate"].mean(skipna=True)),
        "macro_null_relevant": float(summ["null_relevant_qualify_rate"].mean(skipna=True)),
        "pearson_cutsize_vs_accuracy": r_size_acc,
        "pearson_cutsize_vs_params": r_size_params,
    }
    print("\n=== Pythia negative-control overall ===")
    print(json.dumps(overall, indent=2))

    # ---- verdict (interpretation, guardrail-safe) ----
    solved = overall["n_cells_with_cut"] >= 3 and overall["max_clean_accuracy"] >= 0.5
    print("\n=== Verdict (de-risking claim 4 vs Tigges et al. 2024) ===")
    if not solved:
        print(
            "UNDERPOWERED NEGATIVE-CONTROL CELL: Pythia is largely unable to solve the\n"
            "evidence->answer task (few cells with a found cut / low clean_acc). Per project\n"
            "guardrails this is a capability-limited cell on a non-law-bearing family; it does\n"
            "NOT bear on claim 4, which stands on the 7 capable law-bearing families. It still\n"
            "documents that the Tigges component-count metric and our position-cut metric are\n"
            "not interchangeable: Pythia is solvable for component-count circuit analysis but\n"
            "underpowered for an evidence->answer min-cut, i.e. they measure different objects."
        )
    elif not math.isnan(r_size_acc) and r_size_acc <= 0.0:
        print(
            f"SUPPORTS HARDNULL: within Pythia, the evidence->answer cut WIDTH vs accuracy\n"
            f"Pearson r = {r_size_acc:.3f} (<= 0: narrows or flat with capability), the SAME\n"
            f"sign as the primary-cell law (r = -0.79). Meanwhile Tigges et al. report COMPONENT\n"
            f"COUNT growing with params on this very family. Same family, opposite-moving metrics\n"
            f"=> the sign clash is an OBJECT difference (node-count vs position-cut), not a\n"
            f"contradiction. Tension reversed into a supporting data point."
        )
    else:
        print(
            f"MIXED: Pythia is solvable (max acc {overall['max_clean_accuracy']:.2f}) but the\n"
            f"within-Pythia cut-size-vs-accuracy r = {r_size_acc:.3f} is positive. Report\n"
            f"honestly: on the negative-control family the position-cut does NOT narrow with\n"
            f"capability. This neither confirms nor refutes the cross-family law (Pythia is\n"
            f"non-law-bearing by design) but must be disclosed; it weakens the 'object\n"
            f"difference' framing and strengthens the alternative that the law is\n"
            f"capability-regime-specific. Inspect per-cell rows before writing."
        )

    out = os.path.join(OUT, f"{TAG}_consolidated.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"cells": summ.to_dict(orient="records"), "overall": overall}, fh, indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
