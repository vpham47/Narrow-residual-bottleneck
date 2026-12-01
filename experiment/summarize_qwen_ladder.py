"""Qwen2.5 within-family scaling ladder for This project (claim-4, the DIRECT answer to
Tigges et al. 2024).

The cleanest test of "more capable -> narrower evidence->answer cut" is a SINGLE family
across scales, measured with the identical position-min-cut + permutation-null protocol.
This assembles the 4-point Qwen2.5 ladder (1.5B, 3B, 7B, 14B) from the per-cell case CSVs
already on disk:
  - 1.5B, 3B, 7B : phase2_<key>_<pack>_cases.csv  (phase2_finer_cut.py, --tag phase2)
  - 14B          : phase3_qwen_instruct_14b_<pack>_cases.csv (same protocol, phase3 run)

Unlike the Pythia negative control (a non-law-bearing family that is underpowered on this
task), Qwen2.5 spans the full capability range here (acc ~0.35 -> ~0.93), so its
cut-size-vs-accuracy slope is a genuine WITHIN-FAMILY scaling law and the most direct
hardnull to Tigges (same family, different object: position-cut width vs component count).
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

# (model_key, scale_num, csv_glob)
LADDER = [
    ("qwen_instruct_1_5b", 1.5, "phase2_qwen_instruct_1_5b_{pack}_cases.csv"),
    ("qwen_instruct_3b", 3.0, "phase2_qwen_instruct_3b_{pack}_cases.csv"),
    ("qwen_instruct_7b", 7.0, "phase2_qwen_instruct_7b_{pack}_cases.csv"),
    ("qwen_instruct_14b", 14.0, "phase3_qwen_instruct_14b_{pack}_cases.csv"),
]
PACKS = ["pack_a", "pack_b"]


def load_cells() -> pd.DataFrame:
    frames = []
    for mk, scale, pat in LADDER:
        for pack in PACKS:
            path = os.path.join(OUT, pat.format(pack=pack))
            if not os.path.exists(path):
                print(f"  (skip missing {os.path.basename(path)})")
                continue
            df = pd.read_csv(path)
            df["model_key"] = mk
            df["scale_num"] = scale
            df["pack"] = pack
            frames.append(df)
    if not frames:
        raise SystemExit("No Qwen ladder CSVs found. Run phase2 on 1.5b/3b first.")
    return pd.concat(frames, ignore_index=True)


def cell_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (mk, scale, pack), g in df.groupby(["model_key", "scale_num", "pack"]):
        valid = g[g["valid_case"]]
        found = valid[valid["cut_found"]]
        rows.append({
            "cell": f"{mk}/{pack}", "scale_num": float(scale),
            "clean_accuracy": float(g["clean_correct"].mean()) if len(g) else math.nan,
            "n_valid": int(len(valid)),
            "cut_found_rate": float(valid["cut_found"].mean()) if len(valid) else math.nan,
            "narrow_cut_rate": float(valid["narrow_cut_case"].mean()) if len(valid) else math.nan,
            "mean_cut_size": float(found["pos_min_cut_size"].mean()) if len(found) else math.nan,
            "null_relevant_qualify_rate": float(found["null_relevant_qualify_rate"].mean()) if len(found) else math.nan,
        })
    return pd.DataFrame(rows).sort_values(["scale_num", "cell"]).reset_index(drop=True)


def safe_pearson(x, y) -> float:
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def main() -> None:
    df = load_cells()
    summ = cell_summary(df)
    pd.set_option("display.width", 160)
    print("\n=== Qwen2.5 within-family ladder (per-cell) ===")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    cut = summ[summ["mean_cut_size"].notna()]
    r_acc = safe_pearson(cut["clean_accuracy"], cut["mean_cut_size"])
    r_params = safe_pearson(cut["scale_num"], cut["mean_cut_size"])

    # --- CONFOUND-FREE estimators (see analysis/qwen_ladder_artifact_investigation.md) ---
    # The naive cross-scale cell means above are biased: each scale's valid+found set is a
    # different difficulty distribution and hard cases at weak scales are left-censored to
    # "no cut". The within-prompt fixed-effect slope controls for WHICH prompts are measured.
    F = df[(df["valid_case"]) & (df["cut_found"])].copy()
    F["pid"] = F["prompt_id"].astype(str) + "|" + F["pack"].astype(str)
    seen = F.groupby("pid")["scale_num"].nunique()
    multi = seen[seen >= 2].index
    M = F[F["pid"].isin(multi)].copy()
    fe_slope = fe_r = float("nan")
    n_fe_obs = int(len(M)); n_fe_prompts = int(M["pid"].nunique())
    if len(M) > 5:
        M["cut_dm"] = M["pos_min_cut_size"] - M.groupby("pid")["pos_min_cut_size"].transform("mean")
        M["ls_dm"] = np.log(M["scale_num"]) - M.groupby("pid")["scale_num"].transform(lambda s: np.log(s).mean())
        if M["ls_dm"].std() > 0:
            fe_slope = float(np.polyfit(M["ls_dm"], M["cut_dm"], 1)[0])
            fe_r = safe_pearson(M["ls_dm"], M["cut_dm"])

    # scale-level means (collapse packs) for a cleaner 4-point monotonicity check
    by_scale = cut.groupby("scale_num").agg(
        clean_accuracy=("clean_accuracy", "mean"),
        mean_cut_size=("mean_cut_size", "mean"),
    ).reset_index().sort_values("scale_num")
    monotone = bool((by_scale["mean_cut_size"].diff().dropna() <= 1e-9).all())

    overall = {
        "n_cells_with_cut": int(len(cut)),
        "scales": [float(s) for s in by_scale["scale_num"]],
        "by_scale_acc": [round(float(a), 3) for a in by_scale["clean_accuracy"]],
        "by_scale_cut_size": [round(float(c), 3) for c in by_scale["mean_cut_size"]],
        "pearson_cutsize_vs_accuracy_NAIVE_BIASED": r_acc,
        "pearson_cutsize_vs_params_NAIVE_BIASED": r_params,
        "cut_size_monotone_decreasing_in_scale_NAIVE": monotone,
        "within_prompt_FE_slope_cut_vs_logscale": fe_slope,
        "within_prompt_FE_partial_r": fe_r,
        "within_prompt_FE_n_obs": n_fe_obs,
        "within_prompt_FE_n_prompts": n_fe_prompts,
    }
    print("\n=== Qwen2.5 ladder overall ===")
    print(json.dumps(overall, indent=2))
    print("\nNOTE: the NAIVE cross-scale cell-mean r is SELECTION-BIASED (see "
          "analysis/qwen_ladder_artifact_investigation.md). The unbiased estimator is the "
          "within-prompt fixed-effect slope below.")

    print("\n=== Verdict (claim 4 — confound-free, within-prompt fixed effect) ===")
    if not math.isnan(fe_slope) and fe_slope < 0:
        print(
            f"SUPPORTS CLAIM 4: within-prompt fixed-effect slope cut~log(scale) = {fe_slope:+.3f}\n"
            f"(partial r = {fe_r:+.3f}, n_obs={n_fe_obs}, n_prompts={n_fe_prompts}). Holding the\n"
            f"prompt fixed, scaling up the model NARROWS the evidence->answer cut. The naive\n"
            f"cell-mean r={r_acc:.2f} is biased by per-scale difficulty selection + censoring."
        )
    else:
        print(f"FE slope = {fe_slope} — inspect; not clearly negative.")

    print("\n=== (legacy) naive cell-mean verdict — BIASED, do not report ===")
    if len(cut) < 3:
        print("INCOMPLETE: <3 cells with a cut.")
    elif not math.isnan(r_acc) and r_acc <= -0.5:
        print(
            f"SUPPORTS CLAIM 4 (strong): within Qwen2.5, cut WIDTH vs accuracy Pearson\n"
            f"r = {r_acc:.3f} across {len(cut)} cells; scale-mean cut size "
            f"{overall['by_scale_cut_size']} at scales {overall['scales']}B "
            f"(monotone-decreasing: {monotone}). This is a SAME-FAMILY scaling law on OUR\n"
            f"object (position-cut), the direct hardnull to Tigges et al.'s component-count\n"
            f"GROWS-with-scale result — different object, same conclusion-direction for ours."
        )
    else:
        print(
            f"WEAK/MIXED: r_acc = {r_acc:.3f} (>{-0.5}). Inspect per-cell rows; the law may be\n"
            f"pack- or cell-noisy. Report honestly, do not overstate."
        )

    out = os.path.join(OUT, "qwen_ladder_consolidated.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"cells": summ.to_dict(orient="records"), "overall": overall}, fh, indent=2)
    print(f"\nwrote {out}")

    # optional figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4.2))
        for _, r in cut.iterrows():
            ax.scatter(r["clean_accuracy"], r["mean_cut_size"], s=60)
            ax.annotate(r["cell"].replace("qwen_instruct_", ""), (r["clean_accuracy"], r["mean_cut_size"]),
                        fontsize=7, xytext=(3, 3), textcoords="offset points")
        if not math.isnan(r_acc):
            x = cut["clean_accuracy"].to_numpy(); y = cut["mean_cut_size"].to_numpy()
            b, a = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            ax.plot(xs, b * xs + a, "--", color="gray")
            ax.text(0.02, 0.02, f"Pearson r = {r_acc:.2f}", transform=ax.transAxes,
                    fontsize=10, va="bottom")
        ax.set_xlabel("clean accuracy (capability)")
        ax.set_ylabel("mean evidence->answer min-cut size")
        ax.set_title("Qwen2.5 within-family: capability -> narrower cut")
        fig.tight_layout()
        figdir = os.path.join(HERE, "analysis", "figures")
        os.makedirs(figdir, exist_ok=True)
        figpath = os.path.join(figdir, "qwen_ladder_cut_size_vs_accuracy.png")
        fig.savefig(figpath, dpi=150)
        print(f"wrote {figpath}")
    except Exception as exc:  # pragma: no cover
        print(f"(figure skipped: {exc})")


if __name__ == "__main__":
    main()
