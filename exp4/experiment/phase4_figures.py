"""Phase 4 centerpiece figures for This project.

Builds the paper-grade deliverables from the per-case CSVs produced in Phases 2-3
(no GPU needed):

  1. cut_size_vs_accuracy.png  -- the cut-size-vs-accuracy law: across (family,scale,
     pack) cells, more-accurate models route evidence->answer through a NARROWER neck.
  2. true_cut_vs_null.png      -- the decisive necessity/specialness control: the
     greedily located min-cut qualifies (rescues+severs) ~100% while a size-matched
     RANDOM cut qualifies ~0-2.5%.
  3. min_cut_sankey.png        -- a Sankey-style schematic of the located min-cut for
     a representative case per family (evidence groups -> neck -> answer).
  4. phase4_law_table.csv      -- the consolidated cross-family/scale law table.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import custom_experiment as ce

WS = Path(__file__).resolve().parent
OUT = WS / "custom_outputs"
FIG = WS / "analysis" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

CELLS = [
    ("phase2_qwen_instruct_7b_pack_a_cases.csv", "Qwen2.5-7B", 7.0, "pack_a"),
    ("phase2_qwen_instruct_7b_pack_b_cases.csv", "Qwen2.5-7B", 7.0, "pack_b"),
    ("phase3_qwen_instruct_14b_pack_a_cases.csv", "Qwen2.5-14B", 14.0, "pack_a"),
    ("phase3_qwen_instruct_14b_pack_b_cases.csv", "Qwen2.5-14B", 14.0, "pack_b"),
    ("phase3_gemma2_it_9b_pack_a_cases.csv", "Gemma2-9B", 9.0, "pack_a"),
]


def load_all() -> pd.DataFrame:
    frames = []
    for fname, label, scale, pack in CELLS:
        p = OUT / fname
        if not p.exists():
            print(f"  (skip missing {fname})")
            continue
        df = pd.read_csv(p)
        df["cell_label"] = label
        df["cell_scale"] = scale
        df["cell_pack"] = pack
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def cell_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (label, scale, pack), g in df.groupby(["cell_label", "cell_scale", "cell_pack"]):
        valid = g[g["valid_case"]]
        found = valid[valid["cut_found"]]
        rows.append({
            "cell": f"{label}/{pack}", "family": label.split("-")[0], "scale": scale,
            "clean_accuracy": float(g["clean_correct"].mean()),
            "n_valid": int(len(valid)),
            "cut_found_rate": float(valid["cut_found"].mean()) if len(valid) else np.nan,
            "narrow_cut_rate": float(valid["narrow_cut_case"].mean()) if len(valid) else np.nan,
            "mean_cut_size": float(found["pos_min_cut_size"].mean()) if len(found) else np.nan,
            "true_cut_qualify_rate": float(valid["cut_found"].mean()) if len(valid) else np.nan,
            "null_relevant_qualify_rate": float(found["null_relevant_qualify_rate"].mean()) if len(found) else np.nan,
            "null_all_qualify_rate": float(found["null_qualify_rate"].mean()) if len(found) else np.nan,
        })
    return pd.DataFrame(rows).sort_values(["family", "scale", "cell"])


def fig_cut_size_vs_accuracy(summ: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    markers = {"Qwen2.5": "o", "Gemma2": "s"}
    colors = {7.0: "#3b76af", 9.0: "#519e3e", 14.0: "#d1812c"}
    for _, r in summ.iterrows():
        ax.scatter(r["clean_accuracy"], r["mean_cut_size"],
                   s=140, marker=markers.get(r["family"], "o"),
                   color=colors.get(r["scale"], "#777"), edgecolor="k", zorder=3)
        ax.annotate(r["cell"], (r["clean_accuracy"], r["mean_cut_size"]),
                    textcoords="offset points", xytext=(7, 4), fontsize=8)
    # trend line
    x = summ["clean_accuracy"].to_numpy(); y = summ["mean_cut_size"].to_numpy()
    if len(x) >= 2:
        b, a = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, a + b * xs, "--", color="gray", zorder=1,
                label=f"trend: size = {a:.2f} + {b:.2f}*acc")
        r_corr = np.corrcoef(x, y)[0, 1]
        ax.text(0.02, 0.02, f"Pearson r = {r_corr:.2f}", transform=ax.transAxes,
                fontsize=9, va="bottom")
    ax.set_xlabel("Clean task accuracy (model capability)")
    ax.set_ylabel("Mean minimal causal cut size (tokens)")
    ax.set_title("This project: cut-size-vs-accuracy law\nmore capable models route through a narrower evidence->answer neck")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "cut_size_vs_accuracy.png", dpi=150)
    plt.close(fig)


def fig_true_cut_vs_null(summ: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    cells = summ["cell"].tolist()
    x = np.arange(len(cells))
    w = 0.27
    ax.bar(x - w, summ["true_cut_qualify_rate"], w, label="located min-cut (greedy)", color="#3b76af")
    ax.bar(x, summ["null_relevant_qualify_rate"], w, label="random size-matched cut (relevant pool)", color="#d1812c")
    ax.bar(x + w, summ["null_all_qualify_rate"], w, label="random size-matched cut (all evidence)", color="#c0c0c0")
    ax.set_xticks(x); ax.set_xticklabels(cells, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Fraction qualifying as a dual\nsufficient-and-necessary cut")
    ax.set_title("This project: the located neck is a real bottleneck, not a random small set\n(necessity+sufficiency control vs permutation null)")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "true_cut_vs_null.png", dpi=150)
    plt.close(fig)


def _position_to_group(row_prompt: Dict, df_row: pd.Series) -> Dict[int, str]:
    """Reconstruct which group each cut position belongs to (for the Sankey)."""
    # Re-encode is overkill; instead map via the prompt's relevant-group structure.
    return {}


def fig_min_cut_sankey(df: pd.DataFrame) -> None:
    """Schematic: for one representative valid+found case per family, show the
    relevant evidence groups, highlight the located min-cut groups, -> answer."""
    fams = ["mode_pick", "route_pick", "tool_mode_pick"]
    # pick best cell (Qwen-14B pack_a) representative cases
    sub = df[(df["cell_label"] == "Qwen2.5-14B") & (df["cell_pack"] == "pack_a")
             & df["valid_case"] & df["cut_found"]]
    if sub.empty:
        sub = df[df["valid_case"] & df["cut_found"]]
    fig, axes = plt.subplots(1, len(fams), figsize=(13, 4.2))
    for ax, fam in zip(axes, fams):
        cand = sub[sub["prompt_family"] == fam]
        ax.set_title(fam, fontsize=11)
        ax.axis("off")
        if cand.empty:
            ax.text(0.5, 0.5, "(no case)", ha="center"); continue
        r = cand.sort_values("pos_min_cut_size").iloc[0]
        rel_groups = ce.relevant_groups_for_family(fam)
        cut_positions = json.loads(str(r["min_cut_positions_json"]))
        n_cut = len(cut_positions)
        # Draw relevant groups on left, answer on right, neck in middle
        y0 = np.linspace(0.15, 0.85, len(rel_groups))
        for gi, (g, yy) in enumerate(zip(rel_groups, y0)):
            ax.text(0.02, yy, g, fontsize=9, va="center")
            ax.plot([0.18, 0.5], [yy, 0.5], color="#bbb", lw=1, zorder=1)
        # neck box
        ax.add_patch(plt.Rectangle((0.46, 0.4), 0.08, 0.2, color="#d1812c", zorder=2))
        ax.text(0.5, 0.5, f"neck\n{n_cut} tok", ha="center", va="center", fontsize=8,
                color="white", zorder=3, fontweight="bold")
        ax.plot([0.54, 0.85], [0.5, 0.5], color="#3b76af", lw=2.5, zorder=1)
        ax.text(0.88, 0.5, f"answer\n={r['correct_label']}", ha="left", va="center", fontsize=9)
        ax.text(0.5, 0.08,
                f"cut size {int(r['pos_min_cut_size'])}, null={float(r['null_relevant_qualify_rate']):.2f}",
                ha="center", fontsize=8, color="#444")
        ax.set_xlim(0, 1.1); ax.set_ylim(0, 1)
    fig.suptitle("This project: minimal causal cut (Sankey schematic) — Qwen2.5-14B / pack_a representative cases",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG / "min_cut_sankey.png", dpi=150)
    plt.close(fig)


def main() -> None:
    df = load_all()
    summ = cell_summary(df)
    summ.to_csv(OUT / "phase4_law_table.csv", index=False)
    print("=== Phase 4 consolidated law table ===")
    print(summ.to_string(index=False))
    fig_cut_size_vs_accuracy(summ)
    fig_true_cut_vs_null(summ)
    fig_min_cut_sankey(df)
    print(f"\nFigures written to {FIG}")
    # headline stats
    macro_true = summ["true_cut_qualify_rate"].mean()
    macro_null = summ["null_relevant_qualify_rate"].mean()
    print(f"\nMacro across {len(summ)} cells: true-cut qualify {macro_true:.3f} vs "
          f"null (relevant) {macro_null:.3f}  -> {macro_true / max(macro_null,1e-9):.0f}x")
    r_corr = np.corrcoef(summ["clean_accuracy"], summ["mean_cut_size"])[0, 1]
    print(f"cut-size-vs-accuracy Pearson r = {r_corr:.3f} (negative => more accurate -> narrower)")


if __name__ == "__main__":
    main()
