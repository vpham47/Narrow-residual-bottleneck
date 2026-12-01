"""Figure 2 (statistical-significance composite) -- CPU-only re-analysis.

Builds the four non-GPU panels of the proposed "Figure 2":
  A. Per-case cut-vs-null separation, pooled across the synthetic benchmark,
     four real-data tasks, and the Pythia negative control -- no cell means,
     one row per case.
  B. Per-case paired McNemar-type test, head-cut vs. top-importance-head,
     per family (uses the exp4/ head-level reproduction, the only place this
     per-case data survives -- see NOTE below).
  C. Per-item paired significance test for the downstream-utility edit
     (min-cut vs. random vs. top-importance probability drop, same item).
  D. Per-case layer-depth profile with Wilson 95% CI ribbons per depth bin,
     instead of a bare rate line.

Every panel writes (1) a per-case/per-item CSV with nothing aggregated away,
and (2) a small JSON with the actual inferential statistic (bootstrap CI,
Wilson CI, or exact paired test) computed on top of it, and (3) a quick
sketch PNG so the shape can be sanity-checked before final styling.

NOTE on provenance (panel B): the script and per-case data that produced the
paper's original Table 3 (Qwen2.5-7B only) are not present in this repo --
only the summary numbers survive in the paper text. The 4-family version
used here is a documented from-scratch reimplementation living in
`exp4/experiment/custom_outputs/ext2e4_*` and `ext2repro_*` (see
ADDITIONAL_EXPERIMENTS_REPORT.md, section E4). This script reads from there.

Usage:
    python fig2_reanalysis.py --workspace . --exp4-workspace ../exp4/experiment

No GPU, no model loading -- pure pandas/numpy/scipy re-analysis of existing
custom_outputs/*.csv files already on disk.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

RNG_SEED = 20260724
N_BOOT = 5000


# --------------------------------------------------------------------------- #
# Small stats helpers (kept dependency-free: no statsmodels)
# --------------------------------------------------------------------------- #

def wilson_ci(successes: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> Tuple[float, float, float]:
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return (math.nan, math.nan, math.nan)
    boots = np.empty(n_boot)
    n = len(values)
    for i in range(n_boot):
        sample = rng.choice(values, size=n, replace=True)
        boots[i] = sample.mean()
    return (float(values.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def exact_mcnemar_degenerate(n_discordant_favoring_cut: int, n_discordant_favoring_other: int) -> float:
    """Exact two-sided McNemar p-value via the sign-test form (valid for any
    b,c including the degenerate c=0 case that occurs here, since the located
    cut passes by construction on every case in this subset)."""
    b, c = n_discordant_favoring_cut, n_discordant_favoring_other
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return float(stats.binomtest(k, n, 0.5, alternative="two-sided").pvalue)


# --------------------------------------------------------------------------- #
# Panel A: per-case cut-vs-null, synthetic + real-task + Pythia, pooled
# --------------------------------------------------------------------------- #

def build_panel_a(ws: Path, out: Path, rng: np.random.Generator) -> None:
    rows: List[Dict] = []

    # --- synthetic primary cells (Table 1) ---
    synth_files = {
        ("Qwen2.5-7B", "pack_a"): "phase2_qwen_instruct_7b_pack_a_cases.csv",
        ("Qwen2.5-7B", "pack_b"): "phase2_qwen_instruct_7b_pack_b_cases.csv",
        ("Qwen2.5-14B", "pack_a"): "phase3_qwen_instruct_14b_pack_a_cases.csv",
        ("Qwen2.5-14B", "pack_b"): "phase3_qwen_instruct_14b_pack_b_cases.csv",
        ("Gemma2-9B", "pack_a"): "phase3_gemma2_it_9b_pack_a_cases.csv",
    }
    for (model, pack), fname in synth_files.items():
        fp = ws / "custom_outputs" / fname
        if not fp.exists():
            print(f"[panelA] MISSING {fp}, skipping")
            continue
        df = pd.read_csv(fp)
        df = df[df["valid_case"] == True]  # noqa: E712
        for _, r in df.iterrows():
            found = bool(r["cut_found"])
            rows.append({
                "source": "Synthetic", "task": "controlled-benchmark", "model_key": model,
                "group": pack, "prompt_id": r.get("prompt_id"), "valid_case": True,
                "cut_found": found, "cut_size": r.get("pos_min_cut_size", np.nan),
                "null_primary": float(r["null_relevant_qualify_rate"]) if found else np.nan,
                "null_strict": float(r["null_qualify_rate"]) if found else np.nan,
            })

    # --- real-task cells (Table 5 family) ---
    real_files = {
        ("SQuAD", "Qwen2.5-7B"): ["ext4c_qwen_instruct_7b_shard0.csv", "ext4c_qwen_instruct_7b_shard1.csv"],
        ("SQuAD", "Qwen2.5-14B"): ["ext4c_qwen_instruct_14b_shard0.csv", "ext4c_qwen_instruct_14b_shard1.csv"],
        ("SQuAD", "Gemma2-9B"): ["ext4c_gemma2_it_9b_shard0.csv", "ext4c_gemma2_it_9b_shard1.csv"],
        ("HotpotQA", "Qwen2.5-7B"): ["ext5_hotpot_qwen_instruct_7b_shard0.csv", "ext5_hotpot_qwen_instruct_7b_shard1.csv"],
        ("HotpotQA", "Gemma2-9B"): ["ext5_hotpot_gemma2_it_9b_shard0.csv", "ext5_hotpot_gemma2_it_9b_shard1.csv"],
        ("HotpotQA", "Qwen3-8B"): ["ext5_hotpot_qwen3_8b_shard0.csv", "ext5_hotpot_qwen3_8b_shard1.csv"],
        ("HotpotQA", "OLMo2-13B"): ["ext5_hotpot_olmo2_it_13b_shard0.csv", "ext5_hotpot_olmo2_it_13b_shard1.csv"],
        ("HotpotQA", "Mistral-Nemo"): ["ext5_hotpot_mistral_nemo_it_shard0.csv", "ext5_hotpot_mistral_nemo_it_shard1.csv"],
        ("GSM8K", "Qwen2.5-7B"): ["ext5_gsm8k_qwen_instruct_7b_shard0.csv", "ext5_gsm8k_qwen_instruct_7b_shard1.csv"],
        ("GSM8K", "Gemma2-9B"): ["ext5_gsm8k_gemma2_it_9b_shard0.csv", "ext5_gsm8k_gemma2_it_9b_shard1.csv"],
        ("GSM8K", "Qwen3-8B"): ["ext5_gsm8k_qwen3_8b_shard0.csv", "ext5_gsm8k_qwen3_8b_shard1.csv"],
        ("NQ-long", "Qwen2.5-7B"): ["ext5nq_nq_qwen_instruct_7b_shard0.csv"],
        ("NQ-long", "Gemma2-9B"): ["ext5nq_nq_gemma2_it_9b_shard0.csv"],
    }
    for (task, model), fnames in real_files.items():
        for fname in fnames:
            fp = ws / "custom_outputs" / fname
            if not fp.exists():
                print(f"[panelA] MISSING {fp}, skipping")
                continue
            shard = fname.rsplit("shard", 1)[-1].split(".")[0]
            df = pd.read_csv(fp)
            for i, r in df.iterrows():
                found = bool(r["cut_found"])
                rows.append({
                    "source": task, "task": task, "model_key": model,
                    "group": f"shard{shard}", "prompt_id": f"{task}_{model}_{shard}_{i}",
                    "valid_case": True,
                    "cut_found": found, "cut_size": r.get("cut_size", np.nan),
                    "null_primary": float(r["null_enlarged"]) if found else np.nan,
                    "null_strict": float(r["null_control_only"]) if found else np.nan,
                })

    # --- Pythia (Table 13, coverage / negative control on the null-beating claim) ---
    pythia_files = [p.name for p in (ws / "custom_outputs").glob("pythia_negctrl_pythia_*_pack_*_cases.csv")]
    for fname in pythia_files:
        fp = ws / "custom_outputs" / fname
        df = pd.read_csv(fp)
        model = fname.split("pythia_negctrl_")[1].split("_pack_")[0]
        pack = "pack_a" if "_pack_a_" in fname else "pack_b"
        df = df[df["valid_case"] == True] if "valid_case" in df.columns else df  # noqa: E712
        for _, r in df.iterrows():
            found = bool(r["cut_found"])
            rows.append({
                "source": "Pythia", "task": "controlled-benchmark", "model_key": model,
                "group": pack, "prompt_id": r.get("prompt_id"), "valid_case": True,
                "cut_found": found, "cut_size": r.get("pos_min_cut_size", np.nan),
                "null_primary": float(r["null_relevant_qualify_rate"]) if found else np.nan,
                "null_strict": float(r["null_qualify_rate"]) if found else np.nan,
            })

    df_all = pd.DataFrame(rows)
    df_all.to_csv(out / "panelA_percase.csv", index=False)
    print(f"[panelA] wrote {len(df_all)} per-case rows -> panelA_percase.csv")

    # --- summary stats: found-rate per source (Wilson) + bootstrap CI on null rates ---
    summary = {"n_boot": N_BOOT, "by_source": {}}
    for source, g in df_all.groupby("source"):
        n_valid = len(g)
        n_found = int(g["cut_found"].sum())
        lo, hi = wilson_ci(n_found, n_valid)
        found_vals = g.loc[g["cut_found"], "null_primary"].to_numpy(dtype=float)
        strict_vals = g.loc[g["cut_found"], "null_strict"].to_numpy(dtype=float)
        m1, l1, h1 = bootstrap_mean_ci(found_vals, rng)
        m2, l2, h2 = bootstrap_mean_ci(strict_vals, rng)
        summary["by_source"][source] = {
            "n_valid": n_valid, "n_found": n_found,
            "found_rate": n_found / n_valid if n_valid else math.nan,
            "found_rate_wilson_ci": [lo, hi],
            "null_primary_mean": m1, "null_primary_boot_ci": [l1, h1],
            "null_strict_mean": m2, "null_strict_boot_ci": [l2, h2],
        }
    found_all = df_all.loc[df_all["cut_found"], "null_primary"].to_numpy(dtype=float)
    m, lo, hi = bootstrap_mean_ci(found_all, rng)
    summary["pooled_null_primary_mean"] = m
    summary["pooled_null_primary_boot_ci"] = [lo, hi]
    summary["pooled_n_found_cases"] = int(df_all["cut_found"].sum())
    (out / "panelA_summary_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[panelA] wrote panelA_summary_stats.json")

    # --- sketch ---
    found_df = df_all[df_all["cut_found"]].copy()
    sources = sorted(found_df["source"].unique())
    fig, ax = plt.subplots(figsize=(10, 5))
    rng_jit = np.random.default_rng(1)
    for i, src in enumerate(sources):
        vals = found_df.loc[found_df["source"] == src, "null_primary"].to_numpy(dtype=float)
        jitter = rng_jit.uniform(-0.35, 0.35, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=8, alpha=0.4, color="#e34948")
        ax.scatter([i], [1.0], marker="_", s=800, color="#2a78d6", linewidths=3)
    ax.set_xticks(range(len(sources)))
    ax.set_xticklabels(sources, rotation=30, ha="right")
    ax.set_ylabel("per-case qualify rate")
    ax.set_title("Panel A sketch: located cut (blue, =1 by construction) vs.\nper-case null-draw qualify rate (red dots), pooled across sources")
    fig.tight_layout()
    fig.savefig(out / "panelA_sketch.png", dpi=150)
    plt.close(fig)
    print("[panelA] wrote panelA_sketch.png")


# --------------------------------------------------------------------------- #
# Panel B: per-case paired test, head-cut vs. top-importance, per family
# --------------------------------------------------------------------------- #

def build_panel_b(exp4_ws: Path, out: Path) -> None:
    files = {
        "Qwen2.5-7B": ["ext2repro_qwen_instruct_7b_pack_a_cases.csv", "ext2repro_qwen_instruct_7b_pack_b_cases.csv"],
        "Gemma2-9B": ["ext2e4_gemma2_it_9b_pack_a_cases.csv", "ext2e4_gemma2_it_9b_pack_b_cases.csv"],
        "Qwen3-8B": ["ext2e4_qwen3_8b_pack_a_cases.csv", "ext2e4_qwen3_8b_pack_b_cases.csv"],
        "Llama-3.2-3B": ["ext2e4_llama32_it_3b_pack_a_cases.csv", "ext2e4_llama32_it_3b_pack_b_cases.csv"],
    }
    rows: List[Dict] = []
    for family, fnames in files.items():
        for fname in fnames:
            fp = exp4_ws / "custom_outputs" / fname
            if not fp.exists():
                print(f"[panelB] MISSING {fp}, skipping")
                continue
            df = pd.read_csv(fp)
            df = df[df["head_cut_found"] == True]  # noqa: E712 -- only cases with a located head-cut
            pack = "pack_a" if "_pack_a_" in fname else "pack_b"
            for _, r in df.iterrows():
                rows.append({
                    "family": family, "pack": pack, "prompt_id": r.get("prompt_id"),
                    "cut_pass": 1,  # by construction: head_cut_found == True means the located set passes
                    "topimp_pass": int(bool(r.get("keyhead_topk_qualify", False))),
                    "random_pass": int(bool(r.get("random_head_null", False))),
                })
    df_pairs = pd.DataFrame(rows)
    df_pairs.to_csv(out / "panelB_percase_pairs.csv", index=False)
    print(f"[panelB] wrote {len(df_pairs)} paired-case rows -> panelB_percase_pairs.csv")

    summary = {}
    for family, g in df_pairs.groupby("family"):
        n = len(g)
        for arm in ("topimp_pass", "random_pass"):
            n_discordant_favoring_cut = int((g[arm] == 0).sum())  # cut=1, other=0
            n_discordant_favoring_other = int((g[arm] == 1).sum() & False)  # structurally impossible (cut always 1)
            # NB: c (cut=0, other=1) is impossible by construction since cut_pass==1 always
            # on this subset -- the exact McNemar sign test therefore degenerates to a
            # one-sided count of "other" failures; report both directions honestly.
            n_other_pass = int(g[arm].sum())
            p = exact_mcnemar_degenerate(n_discordant_favoring_cut, 0)
            summary.setdefault(family, {})[arm] = {
                "n_cases": n,
                "n_other_arm_pass": n_other_pass,
                "other_arm_pass_rate": n_other_pass / n if n else math.nan,
                "n_discordant_favoring_cut": n_discordant_favoring_cut,
                "exact_mcnemar_p_two_sided": p,
            }
    (out / "panelB_mcnemar_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[panelB] wrote panelB_mcnemar_summary.json")

    # --- sketch: per-case paired strip, one row of dots per family ---
    families = sorted(df_pairs["family"].unique())
    fig, axes = plt.subplots(len(families), 1, figsize=(10, 2.2 * len(families)), sharex=False)
    if len(families) == 1:
        axes = [axes]
    for ax, family in zip(axes, families):
        g = df_pairs[df_pairs["family"] == family].reset_index(drop=True)
        x = np.arange(len(g))
        ax.scatter(x, np.ones(len(g)), s=14, color="#2a78d6", label="located cut (always passes)")
        colors = np.where(g["topimp_pass"] == 1, "#eda100", "#cccccc")
        ax.scatter(x, np.zeros(len(g)), s=14, c=colors, label="top-importance set")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["top-imp", "cut"])
        ax.set_title(f"{family}  (n={len(g)}, top-imp pass={int(g['topimp_pass'].sum())})", fontsize=9)
        ax.set_xticks([])
    axes[0].legend(loc="upper right", fontsize=7)
    fig.suptitle("Panel B sketch: paired per-case outcome, located cut vs. top-importance set")
    fig.tight_layout()
    fig.savefig(out / "panelB_sketch.png", dpi=150)
    plt.close(fig)
    print("[panelB] wrote panelB_sketch.png")


# --------------------------------------------------------------------------- #
# Panel C: per-item paired significance test, downstream utility
# --------------------------------------------------------------------------- #

def build_panel_c(ws: Path, out: Path, rng: np.random.Generator) -> None:
    files = {
        ("Qwen2.5-7B", "pack_a"): "ext3_qwen_instruct_7b_pack_a.csv",
        ("Qwen2.5-7B", "pack_b"): "ext3_qwen_instruct_7b_pack_b.csv",
        ("Qwen2.5-14B", "pack_a"): "ext3_qwen_instruct_14b_pack_a.csv",
        ("Qwen2.5-14B", "pack_b"): "ext3_qwen_instruct_14b_pack_b.csv",
        ("Gemma2-9B", "pack_a"): "ext3_gemma2_it_9b_pack_a.csv",
        ("Gemma2-9B", "pack_b"): "ext3_gemma2_it_9b_pack_b.csv",
    }
    rows: List[Dict] = []
    for (model, pack), fname in files.items():
        fp = ws / "custom_outputs" / fname
        if not fp.exists():
            print(f"[panelC] MISSING {fp}, skipping")
            continue
        df = pd.read_csv(fp)
        df = df[df["skipped"] == False]  # noqa: E712
        for _, r in df.iterrows():
            rows.append({
                "model_key": model, "pack": pack, "prompt_id": r.get("prompt_id"),
                "mincut_drop": float(r["mincut_pA_drop"]), "topimp_drop": float(r["topimp_pA_drop"]),
                "random_drop": float(r["random_pA_drop"]),
                "mincut_broke": bool(r["mincut_broke_A"]), "topimp_broke": bool(r["topimp_broke_A"]),
                "random_broke": bool(r["random_broke_A"]),
            })
    df_items = pd.DataFrame(rows)
    df_items.to_csv(out / "panelC_peritem_pairs.csv", index=False)
    print(f"[panelC] wrote {len(df_items)} per-item rows -> panelC_peritem_pairs.csv")

    summary = {"pooled": {}, "by_model": {}}

    def paired_stats(a: np.ndarray, b: np.ndarray, rng_: np.random.Generator) -> Dict:
        diff = a - b
        try:
            wstat, wp = stats.wilcoxon(a, b)
        except ValueError:
            wstat, wp = (math.nan, math.nan)
        m, lo, hi = bootstrap_mean_ci(diff, rng_)
        return {"n": int(len(diff)), "mean_diff": m, "boot_ci_95": [lo, hi],
                "wilcoxon_stat": float(wstat), "wilcoxon_p": float(wp)}

    summary["pooled"]["mincut_vs_random"] = paired_stats(
        df_items["mincut_drop"].to_numpy(), df_items["random_drop"].to_numpy(), rng)
    summary["pooled"]["mincut_vs_topimp"] = paired_stats(
        df_items["mincut_drop"].to_numpy(), df_items["topimp_drop"].to_numpy(), rng)
    for model, g in df_items.groupby("model_key"):
        summary["by_model"][model] = {
            "mincut_vs_random": paired_stats(g["mincut_drop"].to_numpy(), g["random_drop"].to_numpy(), rng),
            "mincut_vs_topimp": paired_stats(g["mincut_drop"].to_numpy(), g["topimp_drop"].to_numpy(), rng),
        }
    (out / "panelC_paired_test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[panelC] wrote panelC_paired_test_summary.json")

    # --- sketch: paired slopegraph, subsample for readability ---
    sample = df_items.sample(n=min(120, len(df_items)), random_state=7).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    for _, r in sample.iterrows():
        ax.plot([0, 1], [r["mincut_drop"], r["random_drop"]], color="#999999", alpha=0.35, linewidth=0.8)
    ax.scatter(np.zeros(len(sample)), sample["mincut_drop"], s=10, color="#2a78d6", label="min-cut edit", zorder=3)
    ax.scatter(np.ones(len(sample)), sample["random_drop"], s=10, color="#e34948", label="random edit", zorder=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["min-cut", "random"])
    ax.set_ylabel("correct-answer probability drop")
    ax.set_title(f"Panel C sketch: paired per-item edits (n={len(sample)} of {len(df_items)} shown)")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "panelC_sketch.png", dpi=150)
    plt.close(fig)
    print("[panelC] wrote panelC_sketch.png")


# --------------------------------------------------------------------------- #
# Panel D: per-case layer-depth profile with Wilson CI per bin
# --------------------------------------------------------------------------- #

def build_panel_d(ws: Path, out: Path) -> None:
    files = {
        "Qwen2.5-7B": ["layerband_qwen_instruct_7b_pack_a_cases.csv", "layerband_qwen_instruct_7b_pack_b_cases.csv"],
        "Gemma2-9B": ["layerband_gemma2_it_9b_pack_a_cases.csv"],
    }
    rows: List[Dict] = []
    for model, fnames in files.items():
        for fname in fnames:
            fp = ws / "custom_outputs" / fname
            if not fp.exists():
                print(f"[panelD] MISSING {fp}, skipping")
                continue
            df = pd.read_csv(fp)
            for _, r in df.iterrows():
                rows.append({
                    "model_key": model, "pack": r.get("pack"), "prompt_id": r.get("prompt_id"),
                    "layer_frac": float(r["layer_frac"]), "cut_found": bool(r["cut_found"]),
                })
    df_all = pd.DataFrame(rows)
    df_all.to_csv(out / "panelD_percase_layerband.csv", index=False)
    print(f"[panelD] wrote {len(df_all)} per-case-per-depth rows -> panelD_percase_layerband.csv")

    bins = []
    for (model, frac), g in df_all.groupby(["model_key", "layer_frac"]):
        n = len(g)
        succ = int(g["cut_found"].sum())
        lo, hi = wilson_ci(succ, n)
        bins.append({"model_key": model, "layer_frac": frac, "n": n, "successes": succ,
                      "rate": succ / n if n else math.nan, "wilson_lo": lo, "wilson_hi": hi})
    df_bins = pd.DataFrame(bins).sort_values(["model_key", "layer_frac"])
    df_bins.to_csv(out / "panelD_wilson_by_depth.csv", index=False)
    print("[panelD] wrote panelD_wilson_by_depth.csv")

    fig, ax = plt.subplots(figsize=(8, 5))
    rng_jit = np.random.default_rng(3)
    colors = {"Qwen2.5-7B": "#2a78d6", "Gemma2-9B": "#7b3fa0"}
    for model in df_bins["model_key"].unique():
        gb = df_bins[df_bins["model_key"] == model]
        ax.plot(gb["layer_frac"], gb["rate"], color=colors.get(model, "black"), label=model)
        ax.fill_between(gb["layer_frac"], gb["wilson_lo"], gb["wilson_hi"], color=colors.get(model, "black"), alpha=0.15)
        gc = df_all[df_all["model_key"] == model]
        jitter = rng_jit.uniform(-0.008, 0.008, size=len(gc))
        ax.scatter(gc["layer_frac"] + jitter, gc["cut_found"].astype(float) + rng_jit.uniform(-0.03, 0.03, size=len(gc)),
                   s=4, alpha=0.15, color=colors.get(model, "black"))
    ax.set_xlabel("patch-site depth (fraction of layers)")
    ax.set_ylabel("cut-found rate (line) / per-case outcome (jitter)")
    ax.set_title("Panel D sketch: layer-depth profile, Wilson 95% CI ribbon over raw per-case jitter")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "panelD_sketch.png", dpi=150)
    plt.close(fig)
    print("[panelD] wrote panelD_sketch.png")


# --------------------------------------------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=".", help="path to experiment/ (main repo)")
    ap.add_argument("--exp4-workspace", default="../exp4/experiment", help="path to exp4/experiment/")
    ap.add_argument("--out", default="fig2_outputs")
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    exp4_ws = Path(args.exp4_workspace).resolve()
    out = (ws / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(RNG_SEED)

    print("=" * 70)
    build_panel_a(ws, out, rng)
    print("=" * 70)
    build_panel_b(exp4_ws, out)
    print("=" * 70)
    build_panel_c(ws, out, rng)
    print("=" * 70)
    build_panel_d(ws, out)
    print("=" * 70)
    print(f"All panel artifacts written to {out}")


if __name__ == "__main__":
    main()
