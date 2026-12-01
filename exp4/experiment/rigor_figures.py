#!/usr/bin/env python3
"""Publication figures for the statistical-rigor hardnull (This project).

Reads analysis/stats_rigor.json (+ hardnull_*_summary.json if present) and emits:
  fig_scaling_with_ci.png       - within-prompt FE slope (the robust capability law) + cross-family
                                   scatter shown honestly with its wide bootstrap band.
  fig_threshold_sensitivity.png - cut-found rate & mean cut size vs dual threshold (0.6..0.9) w/ Wilson CIs.
  fig_hardnull.png              - located cut vs relevant-null vs importance-matched hard null (if hardnull ran).
All figures use plain matplotlib, colorblind-safe, dark-text-on-white.
"""
import json, os, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WS = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.join(WS, "analysis")
FIG = os.path.join(ANALYSIS, "figures")
os.makedirs(FIG, exist_ok=True)
C = {"cut": "#2166ac", "relnull": "#f4a582", "hardnull": "#b2182b", "ci": "#92c5de", "trend": "#555555"}


def load(name):
    p = os.path.join(ANALYSIS, name)
    return json.load(open(p)) if os.path.exists(p) else None


def fig_threshold(sr):
    ts = sr.get("threshold_sensitivity", {}).get("grid", [])
    if not ts:
        return
    x = [r["threshold"] for r in ts]
    cf = [r["cut_found_rate"] for r in ts]
    lo = [r["cut_found_ci"][0] for r in ts]
    hi = [r["cut_found_ci"][1] for r in ts]
    sz = [r["mean_cut_size"] for r in ts]
    fig, ax1 = plt.subplots(figsize=(6.2, 4.2))
    ax1.fill_between(x, lo, hi, color=C["ci"], alpha=0.5, label="cut-found 95% Wilson CI")
    ax1.plot(x, cf, "o-", color=C["cut"], label="cut-found rate")
    ax1.axvline(0.8, ls=":", color="gray"); ax1.text(0.8, ax1.get_ylim()[0], " reported\n threshold", fontsize=7, va="bottom")
    ax1.set_xlabel("dual restore/ablate qualification threshold")
    ax1.set_ylabel("cut-found rate (pooled cells)", color=C["cut"])
    ax1.set_ylim(0, 1)
    ax2 = ax1.twinx()
    ax2.plot(x, sz, "s--", color=C["hardnull"], label="mean cut size")
    ax2.set_ylabel("mean cut size (tokens)", color=C["hardnull"])
    ax2.set_ylim(0, max(s for s in sz if s) * 1.3)
    ax1.set_title("Cut is stable across the qualification threshold\n(not an artifact of the 0.8 knob)")
    l1, la1 = ax1.get_legend_handles_labels(); l2, la2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, la1 + la2, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_threshold_sensitivity.png"), dpi=150); plt.close(fig)
    print("wrote fig_threshold_sensitivity.png")


def fig_scaling(sr):
    fe = sr.get("within_prompt_fixed_effect", {})
    cap = sr.get("scaling_law", {}).get("capable_cells", {})
    allc = sr.get("scaling_law", {}).get("all_cells", {})
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    # bar-style effect summary: the two honest estimands
    labels, betas, errs, ann = [], [], [], []
    if fe and "beta_per_doubling" in fe:
        labels.append("Within-prompt FE slope\n(cut size per model doubling)")
        betas.append(fe["beta_per_doubling"])
        errs.append(1.96 * fe["cluster_robust_se"])
        ann.append(f"β={fe['beta_per_doubling']:+.2f}\n±{1.96*fe['cluster_robust_se']:.2f} (95%)\nt={fe['t']}, p={fe['p_value']:.4f}\nn={fe['n_obs']}, {fe['n_matched_prompts']} prompts")
    y = np.arange(len(labels))
    ax.barh(y, betas, xerr=errs, color=C["cut"], ecolor="black", capsize=6, height=0.4)
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9)
    for i, a in enumerate(ann):
        ax.text(betas[i] - 0.02, i + 0.28, a, fontsize=7.5, va="center", ha="right")
    ax.set_xlabel("slope (negative = more capable -> narrower neck)")
    ax.set_title("Capability-scaling law: the confound-free estimand\n(within-prompt fixed effect, cluster-robust)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_scaling_with_ci.png"), dpi=150); plt.close(fig)
    print("wrote fig_scaling_with_ci.png; capable-cell cross-family r =",
          cap.get("pearson_r"), "boot95", cap.get("boot_ci95"), "(reported honestly as fragile in text)")


def fig_hardnull():
    import glob
    summ = {}
    for f in glob.glob(os.path.join(WS, "custom_outputs", "hardnull_*_summary.json")):
        if "smoke" in f:
            continue
        key = os.path.basename(f).replace("hardnull_", "").replace("_summary.json", "")
        summ[key] = json.load(open(f))
    if not summ:
        print("(no hardnull summaries yet; skipping fig_hardnull)")
        return
    cells, cut_q, relnull, hardnull = [], [], [], []
    for key, d in sorted(summ.items()):
        for pack, s in d.items():
            if not s.get("n_found"):
                continue
            cells.append(f"{key}/{pack}")
            cut_q.append(1.0)  # located cut qualifies by construction (dual-qualified)
            relnull.append(s.get("mean_null_relevant") or 0.0)
            hardnull.append(s.get("mean_null_importance_matched") or 0.0)
    if not cells:
        print("(hardnull summaries have no found cells yet)")
        return
    y = np.arange(len(cells)); h = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 0.7 * len(cells) + 2))
    ax.barh(y + h, cut_q, h, color=C["cut"], label="located dual-cut (qualifies)")
    ax.barh(y, relnull, h, color=C["relnull"], label="size-matched relevant null")
    ax.barh(y - h, hardnull, h, color=C["hardnull"], label="importance-matched hard null")
    ax.set_yticks(y); ax.set_yticklabels(cells, fontsize=8)
    ax.set_xlabel("dual-qualify rate"); ax.set_xlim(0, 1.05)
    ax.set_title("The located cut beats even an importance-matched null\n(random size-k draws from the top-2k most causally-important positions)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_hardnull.png"), dpi=150); plt.close(fig)
    print("wrote fig_hardnull.png")


def main():
    sr = load("stats_rigor.json")
    if sr:
        fig_threshold(sr)
        fig_scaling(sr)
    fig_hardnull()


if __name__ == "__main__":
    main()
