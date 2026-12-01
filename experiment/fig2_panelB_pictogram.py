"""Figure 2, Panel B -- real redesign: unit-square pictogram, not paired lines.

The located cut passes by construction on every case in this subset (that's the
definition of "head-cut found") -- so it carries no information as a plotted
variable and doesn't need its own track. The only thing that varies case-by-case
is whether the same-size top-importance-head set independently passes the dual
test. This redesign puts the full panel budget into that one variable: one small
square per case, precise grid, sorted so the rare passing cases (a handful) form a
visible block instead of being lost in noise or smeared across a fan of lines.

Data: panelB_percase_pairs.csv (already computed by fig2_reanalysis.py -- no
re-analysis here, just a different chart grammar on the same per-case rows) and
panelB_mcnemar_summary.json for the exact p-values.

Usage:
    python fig2_panelB_pictogram.py --workspace .
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fig2_style import BLUE, YELLOW, GRAY, INK, apply_style

FAIL_FILL = "#eef0f2"
FAIL_EDGE = "#c7cbd1"
PASS_FILL = YELLOW
PASS_EDGE = "#a56d00"

FAMILY_ORDER = ["Qwen2.5-7B", "Gemma2-9B", "Qwen3-8B", "Llama-3.2-3B"]


def draw_grid(ax, n_fail: int, n_pass: int, family: str, p_value: float) -> None:
    n = n_fail + n_pass
    cols = max(1, math.ceil(math.sqrt(n)))
    rows = math.ceil(n / cols)

    # fails fill the grid first, in reading order; passes are appended, so they land
    # together in the last cells (bottom-right) as a visually distinct cluster.
    order = (["fail"] * n_fail) + (["pass"] * n_pass)

    for idx, kind in enumerate(order):
        r, c = divmod(idx, cols)
        y = rows - 1 - r  # top row first
        if kind == "pass":
            face, edge, lw, z = PASS_FILL, PASS_EDGE, 0.9, 3
        else:
            face, edge, lw, z = FAIL_FILL, FAIL_EDGE, 0.5, 1
        ax.add_patch(plt.Rectangle((c, y), 0.86, 0.86, facecolor=face, edgecolor=edge,
                                    linewidth=lw, zorder=z))

    ax.set_xlim(-0.3, cols + 0.1)
    ax.set_ylim(-0.3, rows + 0.6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    p_str = f"{p_value:.1e}" if p_value >= 1e-99 else "<1e-99"
    ax.set_title(
        f"{family}\nn = {n}   top-imp. passes = {n_pass} ({n_pass/n:.0%})\nexact McNemar p = {p_str}",
        fontsize=8.3, color=INK, pad=6,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=".")
    ap.add_argument("--out", default="fig2_outputs")
    args = ap.parse_args()
    apply_style()

    ws = Path(args.workspace).resolve()
    out = (ws / args.out) if not Path(args.out).is_absolute() else Path(args.out)

    df = pd.read_csv(out / "panelB_percase_pairs.csv")
    with open(out / "panelB_mcnemar_summary.json", encoding="utf-8") as fh:
        stats = json.load(fh)

    families = [f for f in FAMILY_ORDER if f in df["family"].unique()]
    fig, axes = plt.subplots(1, len(families), figsize=(10.2, 3.4))
    if len(families) == 1:
        axes = [axes]

    for ax, family in zip(axes, families):
        g = df[df["family"] == family]
        n_pass = int(g["topimp_pass"].sum())
        n_fail = len(g) - n_pass
        p = stats[family]["topimp_pass"]["exact_mcnemar_p_two_sided"]
        draw_grid(ax, n_fail, n_pass, family, p)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=FAIL_FILL, edgecolor=FAIL_EDGE, linewidth=0.6,
                       label="top-importance set fails the dual test"),
        plt.Rectangle((0, 0), 1, 1, facecolor=PASS_FILL, edgecolor=PASS_EDGE, linewidth=0.9,
                       label="top-importance set independently passes"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8.3)
    fig.text(0.5, 1.06, "The located cut passes on all cases shown (by construction). Each square is one case;\ncolor is whether the same-size top-importance-head set independently qualifies.",
              ha="center", fontsize=8.6, color=INK)
    fig.tight_layout(rect=[0, 0.05, 1, 1.02])
    fig.savefig(out / "panelB_pictogram.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("[panelB pictogram] wrote panelB_pictogram.png")


if __name__ == "__main__":
    main()
