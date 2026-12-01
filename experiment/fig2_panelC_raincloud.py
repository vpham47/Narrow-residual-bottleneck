"""Figure 2, Panel C -- real redesign: raincloud of the paired per-item difference.

Every downstream-utility item got three edits (min-cut, top-importance, random) on
the SAME item -- the natural statistical object is not three separate arms plotted
side by side but the paired DIFFERENCE, since that's what the paired significance
test (Wilcoxon signed-rank / paired bootstrap, already computed in
panelC_paired_test_summary.json) actually operates on. This draws that difference
as a raincloud: a half-violin (the full density, nothing binned), a jittered strip
underneath showing every one of the 214 items as its own point, and the mean +
bootstrap 95% CI as a marker -- all in one read, referenced against a dashed line
at zero (no effect).

Data: panelC_peritem_pairs.csv + panelC_paired_test_summary.json, both already
computed by fig2_reanalysis.py.

Usage:
    python fig2_panelC_raincloud.py --workspace .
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
from scipy.stats import gaussian_kde

from fig2_style import BLUE, RED, YELLOW, INK, apply_style

ROWS = [
    ("mincut_vs_random", "min-cut  vs.  random edit", RED),
    ("mincut_vs_topimp", "min-cut  vs.  top-importance edit", YELLOW),
]


def half_violin(ax, values: np.ndarray, y0: float, color: str, height: float = 0.62) -> None:
    if len(values) < 3 or np.allclose(values, values[0]):
        return
    kde = gaussian_kde(values)
    xs = np.linspace(values.min() - 0.03, values.max() + 0.03, 400)
    density = kde(xs)
    density = density / density.max() * height
    ax.fill_between(xs, y0, y0 + density, color=color, alpha=0.25, linewidth=0, zorder=2)
    ax.plot(xs, y0 + density, color=color, linewidth=1.0, alpha=0.7, zorder=3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=".")
    ap.add_argument("--out", default="fig2_outputs")
    args = ap.parse_args()
    apply_style()

    ws = Path(args.workspace).resolve()
    out = (ws / args.out) if not Path(args.out).is_absolute() else Path(args.out)

    df = pd.read_csv(out / "panelC_peritem_pairs.csv")
    with open(out / "panelC_paired_test_summary.json", encoding="utf-8") as fh:
        stats = json.load(fh)["pooled"]

    df["diff_random"] = df["mincut_drop"] - df["random_drop"]
    df["diff_topimp"] = df["mincut_drop"] - df["topimp_drop"]

    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    rng = np.random.default_rng(5)

    row_h = 1.0
    for i, (key, label, color) in enumerate(ROWS):
        y0 = i * row_h
        col = "diff_random" if key == "mincut_vs_random" else "diff_topimp"
        vals = df[col].to_numpy(dtype=float)

        half_violin(ax, vals, y0 + 0.06, color)

        strip_y = y0 - 0.20 + rng.uniform(-0.09, 0.09, size=len(vals))
        ax.scatter(vals, strip_y, s=7, color=color, alpha=0.35, linewidths=0, zorder=2)

        s = stats[key]
        m, lo, hi = s["mean_diff"], s["boot_ci_95"][0], s["boot_ci_95"][1]
        ax.plot([lo, hi], [y0 - 0.42, y0 - 0.42], color=INK, linewidth=1.4, zorder=5)
        ax.scatter([m], [y0 - 0.42], s=26, color=INK, zorder=6)

        p = s["wilcoxon_p"]
        p_str = f"p = {p:.1e}" if p >= 1e-99 else "p < 1e-99"
        ax.annotate(
            f"{label}\nmean diff = {m:.2f}  [{lo:.2f}, {hi:.2f}]   {p_str}   (n={s['n']})",
            xy=(1.02, y0 + 0.08), xycoords=("axes fraction", "data"),
            ha="left", va="center", fontsize=8.2, color=INK,
        )

    ax.axvline(0.0, color="#999999", linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
    ax.set_xlim(-0.15, 1.05)
    ax.set_ylim(-0.75, len(ROWS) * row_h + 0.55)
    ax.set_yticks([])
    ax.set_xlabel("paired difference in correct-answer probability drop\n(min-cut edit  −  comparison edit, same item)", fontsize=8.8)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)

    handles = [
        plt.Line2D([0], [0], color=INK, marker="o", markersize=5, linewidth=1.4,
                    label="mean ± bootstrap 95% CI"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#999999", alpha=0.5,
                    markersize=5, label="one item (n=214 per row)"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.28), ncol=2, fontsize=8)
    fig.suptitle("Panel C — every item's paired edit-vs-edit difference, not three separate arms",
                 fontsize=10.5, x=0.02, ha="left", y=1.03)
    fig.tight_layout(rect=[0, 0.02, 0.78, 0.95])
    fig.savefig(out / "panelC_raincloud.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("[panelC raincloud] wrote panelC_raincloud.png")


if __name__ == "__main__":
    main()
