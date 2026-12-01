"""Shared within-prompt fixed-effect estimator for a second/third scaling ladder (E2).

Extracted from the original gemma_fe.py (2-point Gemma2 version) so gemma_fe.py and
llama_fe.py (and any future ladder) use IDENTICAL statistics rather than two copies that
could silently drift apart. Same estimand as stats_rigor.within_prompt_fe() (the Qwen2.5
ladder's load-bearing estimator): cut_size ~ log2(scale) + prompt fixed effects,
cluster-robust SE by prompt, plus the matched-pair narrowing-sign rate the plan's E2
report section asks for.
"""
from __future__ import annotations

import math
import os
from itertools import combinations
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def matched_pair_sign_rate(d: pd.DataFrame) -> Dict[str, Any]:
    """For every prompt with cut_size at >=2 scales, look at every pair of scales it has
    data for and check whether the cut is narrower at the larger scale."""
    narrowing = widening = tied = 0
    for _, g in d.groupby("prompt_id"):
        rows = g.drop_duplicates(subset="scale").sort_values("scale")
        if len(rows) < 2:
            continue
        for (_, a), (_, b) in combinations(rows.iterrows(), 2):
            if a["scale"] == b["scale"]:
                continue
            lo, hi = (a, b) if a["scale"] < b["scale"] else (b, a)
            diff = hi["y"] - lo["y"]
            if diff < 0:
                narrowing += 1
            elif diff > 0:
                widening += 1
            else:
                tied += 1
    total = narrowing + widening + tied
    return {
        "n_pairs": total, "narrowing_pairs": narrowing, "widening_pairs": widening,
        "tied_pairs": tied,
        "narrowing_rate": round(narrowing / total, 4) if total else math.nan,
    }


def load_cells(out_dir: str, scales: Sequence[Tuple[str, float, str]]
               ) -> Tuple[List[pd.DataFrame], List[float], List[str]]:
    """scales: list of (csv_filename, scale_num, pack_label). Returns (frames,
    available_scales, missing_filenames)."""
    frames: List[pd.DataFrame] = []
    available_scales = set()
    missing: List[str] = []
    for fname, scale, pack in scales:
        p = os.path.join(out_dir, fname)
        if not os.path.exists(p):
            missing.append(fname)
            continue
        d = pd.read_csv(p)
        v = d[(d["valid_case"] == True) & (d["cut_found"] == True)].copy()
        v["scale"] = scale
        v["pack"] = pack
        available_scales.add(scale)
        frames.append(v[["prompt_id", "scale", "pack", "pos_min_cut_size", "clean_correct"]])
    return frames, sorted(available_scales), missing


def naive_cell_means(frames: List[pd.DataFrame]) -> Dict[str, float]:
    """NAIVE (not confound-free) per-scale mean cut size -- report alongside the FE as a
    caveat, not the load-bearing number (see analysis/qwen_ladder_artifact_investigation.md
    for why the naive cross-scale mean is a known selection-artifact trap)."""
    if not frames:
        return {}
    d = pd.concat(frames, ignore_index=True)
    return {str(k): round(float(v), 3) for k, v in d.groupby("scale")["pos_min_cut_size"].mean().items()}


def within_prompt_fe(frames: List[pd.DataFrame]) -> Dict[str, Any]:
    if not frames:
        return {"note": "no cells available yet"}
    d = pd.concat(frames, ignore_index=True)
    d["x"] = np.log2(d["scale"])
    d["y"] = d["pos_min_cut_size"].astype(float)
    counts = d.groupby("prompt_id")["scale"].nunique()
    matched = counts[counts >= 2].index
    dm = d[d["prompt_id"].isin(matched)].copy()
    if dm["prompt_id"].nunique() < 3:
        return {"note": "insufficient matched prompts across >=2 scales",
                "n_matched_prompts": int(dm["prompt_id"].nunique()), "n_obs": int(len(dm))}
    dm["xw"] = dm["x"] - dm.groupby("prompt_id")["x"].transform("mean")
    dm["yw"] = dm["y"] - dm.groupby("prompt_id")["y"].transform("mean")
    xw = dm["xw"].to_numpy()
    yw = dm["yw"].to_numpy()
    denom = float((xw * xw).sum())
    if denom == 0:
        return {"note": "no within-prompt scale variation (degenerate)"}
    beta = float((xw * yw).sum() / denom)
    resid = yw - beta * xw
    clusters = dm["prompt_id"].to_numpy()
    meat = sum(float((xw[clusters == c] * resid[clusters == c]).sum()) ** 2 for c in np.unique(clusters))
    G = len(np.unique(clusters))
    bread = 1.0 / denom
    se = math.sqrt(bread * meat * bread * (G / (G - 1))) if G > 1 else float("nan")
    dof = G - 1
    t = beta / se if se else float("nan")
    pval = float(2 * stats.t.sf(abs(t), dof)) if se else float("nan")
    sign_rate = matched_pair_sign_rate(dm)
    return {
        "beta_per_doubling": round(beta, 4), "cluster_robust_se": round(se, 4),
        "t": round(t, 3), "p_value": round(pval, 6), "dof_clusters": int(dof),
        "n_matched_prompts": int(G), "n_obs": int(len(dm)),
        "matched_pair_sign_rate": sign_rate,
    }


def build_verdict(family_label: str, fe: Dict[str, Any], available_scales: List[float],
                   qwen_reference: Dict[str, Any]) -> str:
    if "beta_per_doubling" not in fe:
        return None
    same_sign = (fe["beta_per_doubling"] < 0) == (qwen_reference["beta_per_doubling"] < 0)
    sig = fe.get("p_value") is not None and fe["p_value"] < 0.05
    sr = fe["matched_pair_sign_rate"]["narrowing_rate"]
    return (
        f"{family_label} within-prompt FE slope = {fe['beta_per_doubling']}/doubling "
        f"(SE={fe['cluster_robust_se']}, t={fe['t']}, p={fe['p_value']}, "
        f"n_obs={fe['n_obs']}, n_clusters={fe['n_matched_prompts']}), matched-pair "
        f"narrowing rate = {sr}. Qwen2.5 reference: {qwen_reference['beta_per_doubling']}/doubling "
        f"(p={qwen_reference['p_value']}). "
        f"{'SAME SIGN' if same_sign else 'SIGN FLIPS vs Qwen2.5'}, "
        f"{'significant at p<0.05' if sig else 'NOT significant at p<0.05'} "
        f"-> the capability-scaling law {'REPLICATES' if (same_sign and sig) else 'DOES NOT (yet) CLEANLY REPLICATE'} "
        f"in this family with the cells currently available ({available_scales}B)."
    )
