"""Shared journal-style constants for the Figure 2 panel scripts."""
from __future__ import annotations

import matplotlib.pyplot as plt

BLUE = "#2a78d6"    # located cut / real result
RED = "#e34948"     # null / random baseline
YELLOW = "#eda100"  # importance-ranking arm
GRAY = "#c9c9c9"    # neutral / non-event
INK = "#2b2b2b"      # text/ink, never used for data identity
AXIS = "#8a8a8a"


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.linewidth": 0.7,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "legend.frameon": False,
        "legend.fontsize": 8,
    })


def style_ax(ax, left=True, bottom=True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    if not left:
        ax.set_yticks([])
    if not bottom:
        ax.set_xticks([])
