"""Figure 2, Panel D -- aesthetic redesign: every case as its own visible dot.

The per-depth-bin counts here are small (n=10 for Gemma2-9B, n=20 for Qwen2.5-7B),
so instead of faint random jitter (which under-renders at low alpha/size and can
still overlap), every case gets a deterministic, non-overlapping position in a small
dot-stack -- "found" cases stack upward from y=1, "not found" cases stack downward
from y=0, like a Wilkinson dot plot. Nothing is binned into a bar; the stack height
*is* the count, literally countable by eye, and the Wilson 95% CI ribbon + rate line
from the original sketch is kept underneath for the same at-a-glance trend context.

Faceted by model (one panel each) rather than overlaid, because the two models'
depth-fraction grids sit close enough together (e.g. 0.250 vs 0.238) that overlaid
dot-stacks would collide.

Correctness note: layerband_cut.py drops invalid cases (wrong argmax or
insufficient scrub-harm) BEFORE the per-depth sweep runs, so every row already in
panelD_percase_layerband.csv is a genuinely valid case -- cut_found=False means "a
valid case where no qualifying cut was found at this depth," not a validity
artifact. Verified against the source script before drawing this.

Usage:
    python fig2_panelD_redesign.py --workspace .
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE = "#2a78d6"
RED = "#e34948"
INK = "#2b2b2b"

plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#888888",
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def stack_offsets(n: int, cols: int = 5, dx: float = 0.016, dy: float = 0.065) -> np.ndarray:
    """Deterministic, centered grid offsets for n points -- guaranteed non-overlapping.
    Returns an (n, 2) array of (dx_offset, row_index) pairs; row_index counts away
    from 0 (caller multiplies by +dy or -dy and adds the baseline y)."""
    if n == 0:
        return np.zeros((0, 2))
    offsets = np.zeros((n, 2))
    for i in range(n):
        row = i // cols
        col = i % cols
        cols_in_row = min(cols, n - row * cols)
        x = (col - (cols_in_row - 1) / 2.0) * dx
        offsets[i] = [x, row]
    return offsets


def draw_model_panel(ax, df_cases: pd.DataFrame, df_bins: pd.DataFrame, model: str) -> None:
    gb = df_bins[df_bins["model_key"] == model].sort_values("layer_frac")
    ax.plot(gb["layer_frac"], gb["rate"], color=INK, linewidth=1.3, alpha=0.55, zorder=2)
    ax.fill_between(gb["layer_frac"], gb["wilson_lo"], gb["wilson_hi"], color=INK, alpha=0.07, zorder=1)
    ax.axhline(1.0, color="#bbbbbb", linewidth=0.7, linestyle=":", zorder=1)
    ax.axhline(0.0, color="#bbbbbb", linewidth=0.7, linestyle=":", zorder=1)

    gc = df_cases[df_cases["model_key"] == model]
    max_rows_seen = 1
    for layer_frac, g in gc.groupby("layer_frac"):
        found = g[g["cut_found"] == True]  # noqa: E712
        not_found = g[g["cut_found"] == False]  # noqa: E712

        off = stack_offsets(len(found))
        if len(off):
            xs = layer_frac + off[:, 0]
            ys = 1.0 + 0.05 + off[:, 1] * 0.065
            ax.scatter(xs, ys, s=42, color=BLUE, edgecolors="white", linewidths=0.6, zorder=4)
            max_rows_seen = max(max_rows_seen, int(off[:, 1].max()) + 1)

        off = stack_offsets(len(not_found))
        if len(off):
            xs = layer_frac + off[:, 0]
            ys = 0.0 - 0.05 - off[:, 1] * 0.065
            ax.scatter(xs, ys, s=42, color=RED, edgecolors="white", linewidths=0.6, zorder=4)
            max_rows_seen = max(max_rows_seen, int(off[:, 1].max()) + 1)

        n = len(g)
        ax.annotate(f"n={n}", xy=(layer_frac, 1.05 + max_rows_seen * 0.065 + 0.09),
                    ha="center", fontsize=7, color="#999999")

    top = 1.05 + max_rows_seen * 0.065 + 0.16
    bot = -1.05 - max_rows_seen * 0.065 - 0.05
    ax.set_ylim(bot, top)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["not found", "found"])
    ax.set_xlabel("patch-site depth (fraction of layers)")
    ax.set_title(f"{model}", fontsize=10.5, loc="left")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=".")
    ap.add_argument("--out", default="fig2_outputs")
    args = ap.parse_args()
    ws = Path(args.workspace).resolve()
    out = (ws / args.out) if not Path(args.out).is_absolute() else Path(args.out)

    df_cases = pd.read_csv(out / "panelD_percase_layerband.csv")
    df_bins = pd.read_csv(out / "panelD_wilson_by_depth.csv")
    models = [m for m in ["Qwen2.5-7B", "Gemma2-9B"] if m in df_cases["model_key"].unique()]

    fig, axes = plt.subplots(1, len(models), figsize=(11.5, 5.6), sharey=False)
    if len(models) == 1:
        axes = [axes]
    for ax, model in zip(axes, models):
        draw_model_panel(ax, df_cases, df_bins, model)

    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor="white",
                   markersize=8, label="valid case: cut found at this depth"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=RED, markeredgecolor="white",
                   markersize=8, label="valid case: no cut found at this depth"),
        plt.Line2D([0], [0], color=INK, lw=1.3, alpha=0.55, label="cut-found rate (+ Wilson 95% CI)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle("Panel D — every valid case at every depth, stacked and countable\n(bottleneck present through mid-depth, absent late, per case not per average)",
                 fontsize=11, y=1.02)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(out / "panelD_dotstack.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("[panelD redesign] wrote panelD_dotstack.png")


if __name__ == "__main__":
    main()
