"""Figure 2, Panels A & B -- aesthetic redesign, still fully per-case (no aggregation).

Reads the per-case CSVs already produced by fig2_reanalysis.py and redraws them with a
different chart grammar:

  Panel A: jittered strip -> small-multiple ECDFs (empirical CDF). Every found case is
           one step in the curve; the located cut is the degenerate point-mass at x=1.
           The horizontal gap between the null's curve and x=1 IS the effect size, and
           it's still just "plot every value," not a binned histogram or a bar.

  Panel B: stacked dot-strips -> bundled paired-line plot (same grammar as Panel C's
           slopegraph, for visual consistency across the composite). Each case is one
           line from "located cut" (always passes) to "top-importance set"
           (passes/fails); a small per-line jitter fans otherwise-identical lines into a
           visible bundle instead of one solid overlapping stroke. Sorted so the rare
           pass-cases (few) are visually grouped instead of scattered.

Color semantics kept identical to the rest of the paper's figures: blue #2a78d6 =
located cut / real result, red #e34948 = null / random baseline, yellow #eda100 = the
importance-ranking arm.

Usage:
    python fig2_panels_AB_redesign.py --workspace .
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE = "#2a78d6"
RED = "#e34948"
YELLOW = "#eda100"
GRAY = "#c7c7c7"
INK = "#2b2b2b"

plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#888888",
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": False,
})

SOURCE_ORDER = ["Synthetic", "SQuAD", "HotpotQA", "GSM8K", "NQ-long"]
# Pythia excluded from this figure: its only role in the current paper is a minor 5th-
# architecture coverage footnote (Appendix M) -- a leftover from the now-deleted scaling-law
# negative control -- and it's the thinnest source by far (27 found cases vs. 143-376 for
# everything else). Still present in panelA_percase.csv if needed elsewhere.


def panel_a_ecdf(out: Path) -> None:
    df = pd.read_csv(out / "panelA_percase.csv")
    found = df[df["cut_found"] == True].copy()  # noqa: E712
    sources = [s for s in SOURCE_ORDER if s in found["source"].unique()]

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.4), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, source in zip(axes, sources):
        vals = np.sort(found.loc[found["source"] == source, "null_primary"].to_numpy(dtype=float))
        n = len(vals)
        y = np.arange(1, n + 1) / n
        # step ECDF, every case is one step -- nothing binned
        ax.step(np.concatenate([[0], vals, [1]]), np.concatenate([[0], y, [1]]),
                where="post", color=RED, linewidth=1.8, zorder=3)
        ax.fill_between(np.concatenate([[0], vals, [1]]), 0, np.concatenate([[0], y, [1]]),
                         step="post", color=RED, alpha=0.08, zorder=1)
        # located cut: degenerate point mass at x=1 (passes on 100% of found cases)
        ax.axvline(1.0, color=BLUE, linewidth=2.0, zorder=4)
        ax.scatter([1.0], [1.0], color=BLUE, s=26, zorder=5)
        gap = 1.0 - float(np.mean(vals))
        ax.annotate(f"gap = {gap:.2f}", xy=(0.98, 0.5), xycoords="axes fraction",
                    ha="right", va="center", fontsize=7.5, color=INK, alpha=0.75)
        ax.set_title(f"{source}  (n = {n})", fontsize=9.5, color=INK, loc="left")
        ax.set_xlim(-0.02, 1.05)
        ax.set_ylim(-0.02, 1.05)

    for ax in axes[len(sources):]:
        ax.axis("off")
    fig.text(0.5, 0.02, "per-case null-draw qualify rate (0 -> 1)", ha="center", fontsize=9.5)
    fig.text(0.015, 0.5, "cumulative fraction of found cases", va="center", rotation=90, fontsize=9.5)

    handles = [
        plt.Line2D([0], [0], color=RED, lw=1.8, label="null draws (ECDF, every found case)"),
        plt.Line2D([0], [0], color=BLUE, lw=2.0, label="located cut (passes on 100% of found cases)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=2,
               frameon=False, fontsize=9)
    fig.suptitle("Panel A — the null's empirical distribution vs. the located cut's point mass at 1.0,\nper source (nothing binned or averaged)",
                 fontsize=11, y=1.01)
    fig.tight_layout(rect=[0.03, 0.05, 1, 0.96])
    fig.savefig(out / "panelA_ecdf.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("[panelA redesign] wrote panelA_ecdf.png")


def panel_b_pairedlines(out: Path) -> None:
    df = pd.read_csv(out / "panelB_percase_pairs.csv")
    families = ["Qwen2.5-7B", "Gemma2-9B", "Qwen3-8B", "Llama-3.2-3B"]
    families = [f for f in families if f in df["family"].unique()]

    with open(out / "panelB_mcnemar_summary.json", encoding="utf-8") as fh:
        stats = json.load(fh)

    fig, axes = plt.subplots(1, len(families), figsize=(11.5, 4.4), sharey=True)
    rng = np.random.default_rng(11)
    for ax, family in zip(axes, families):
        g = df[df["family"] == family].copy()
        # sort so the rare "top-importance passes" cases are grouped and drawn last (on top)
        g = g.sort_values("topimp_pass", ascending=True).reset_index(drop=True)
        n = len(g)
        n_pass = int(g["topimp_pass"].sum())
        jitter_x = rng.uniform(-0.03, 0.03, size=n)
        jitter_y0 = rng.uniform(-0.035, 0.035, size=n)
        jitter_y1 = rng.uniform(-0.035, 0.035, size=n)
        for i, row in g.iterrows():
            is_pass = row["topimp_pass"] == 1
            color = YELLOW if is_pass else GRAY
            lw = 1.6 if is_pass else 0.7
            alpha = 0.95 if is_pass else 0.35
            zorder = 5 if is_pass else 2
            ax.plot([0 + jitter_x[i], 1 + jitter_x[i]],
                     [1 + jitter_y0[i], row["topimp_pass"] + jitter_y1[i]],
                     color=color, linewidth=lw, alpha=alpha, zorder=zorder, solid_capstyle="round")
        ax.scatter(np.zeros(n) + jitter_x, np.ones(n) + jitter_y0, s=10, color=BLUE, zorder=6, edgecolors="none")
        pass_mask = (g["topimp_pass"] == 1).to_numpy()
        ax.scatter((np.ones(n) + jitter_x)[~pass_mask], (g["topimp_pass"].to_numpy() + jitter_y1)[~pass_mask],
                   s=10, color=GRAY, zorder=3, edgecolors="none")
        ax.scatter((np.ones(n) + jitter_x)[pass_mask], (g["topimp_pass"].to_numpy() + jitter_y1)[pass_mask],
                   s=22, color=YELLOW, zorder=6, edgecolors="white", linewidths=0.6)

        p = stats[family]["topimp_pass"]["exact_mcnemar_p_two_sided"]
        p_str = f"p = {p:.1e}" if p >= 1e-99 else "p < 1e-99"
        ax.set_xlim(-0.25, 1.25)
        ax.set_ylim(-0.3, 1.3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["located\ncut", "top-\nimportance"], fontsize=8.5)
        ax.set_yticks([])
        ax.set_title(f"{family}\nn={n}, passes={n_pass} ({n_pass/n:.0%})\nexact McNemar {p_str}",
                     fontsize=8.5, color=INK)

    axes[0].set_ylabel("qualifies (1) / fails (0)", fontsize=9)
    handles = [
        plt.Line2D([0], [0], color=GRAY, lw=1.5, alpha=0.6, label="top-importance fails (majority)"),
        plt.Line2D([0], [0], color=YELLOW, lw=1.8, label="top-importance passes (rare)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Panel B — every case, paired: located cut always qualifies; top-importance set almost never does",
                 fontsize=11, y=1.03)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(out / "panelB_pairedlines.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("[panelB redesign] wrote panelB_pairedlines.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=".")
    ap.add_argument("--out", default="fig2_outputs")
    args = ap.parse_args()
    ws = Path(args.workspace).resolve()
    out = (ws / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    panel_a_ecdf(out)
    panel_b_pairedlines(out)


if __name__ == "__main__":
    main()
