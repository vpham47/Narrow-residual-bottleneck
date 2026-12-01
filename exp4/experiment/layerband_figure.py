#!/usr/bin/env python3
"""Figure: cut-found rate vs network depth, showing the cut lives in a band of layers
(not just the fixed middle layer). Reads layerband_*_summary.json."""
import json, glob, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WS = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(WS, "analysis", "figures")
os.makedirs(FIG, exist_ok=True)
COLORS = ["#2166ac", "#4393c3", "#b2182b"]

series = []
cons = json.load(open(os.path.join(WS, "analysis", "layerband_consolidated.json")))
NAMES = {"qwen_instruct_7b": "Qwen2.5-7B", "gemma2_it_9b": "Gemma2-9B"}
for key, prof in cons.items():
    mk = key.rsplit("_pack_", 1)[0]
    pack = "pack_" + key.rsplit("_pack_", 1)[1]
    label = NAMES.get(mk, mk)
    xs = sorted(float(k) for k in prof)
    ys = [prof[f"{x}" if f"{x}" in prof else str(x)]["cut_found"] for x in xs]
    series.append((f"{label}/{pack}", xs, ys))

if series:
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for i, (lab, xs, ys) in enumerate(series):
        ax.plot(xs, ys, "o-", color=COLORS[i % len(COLORS)], label=lab, linewidth=2, markersize=7)
    ax.axvspan(0.2, 0.6, alpha=0.08, color="green")
    ax.text(0.4, 0.05, "cut-bearing band", ha="center", fontsize=8, color="green")
    ax.set_xlabel("network depth (fraction of layers)")
    ax.set_ylabel("cut-found rate")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("The cut lives in a band of early-to-middle layers,\nnot only the fixed middle layer")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_layerband.png"), dpi=150)
    print("wrote fig_layerband.png with", len(series), "series")
else:
    print("no layerband summaries found")
