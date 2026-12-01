"""Shared helpers for the 1.5B/3B "crossing slope" growth + selection-artifact check.

This extends (does not modify) the existing within-prompt FE estimator used by
ladder_fe_lib.py / qwen_ladder_extended_fe.py to two things that estimator doesn't do:

  1. A "balanced panel" variant that requires a prompt to be admissible (valid_case &
     cut_found) at ALL of a given scale list, not just >=2 of them (needed for the
     "admissible at all four scales" free-bonus check).
  2. A difficulty-controlled refit: cut_size ~ log2(scale) + prompt FE + covariate,
     cluster-robust SE, to check whether the crossing slope survives controlling for a
     per-case difficulty proxy.

Difficulty proxy (Delta(x)): this repo has no pre-existing "delta_x" construct (checked --
`clean_correct` is a plain bool everywhere, and neither `custom_experiment.py` nor
`phase2_finer_cut.py` computes a decision-boundary margin in the `*_cases.csv` output).
The only continuous per-case covariate actually present in these CSVs is `harm` (=
clean_prob - scrub_prob, the drop in probability of the correct label after scrubbing),
which is exactly the covariate `analysis/qwen_ladder_artifact_investigation.md` itself
already uses to characterize per-prompt difficulty and diagnose the admission-selection
bias in this same regression. We use `harm` as Delta(x). If a different quantity was
intended, swap COVARIATE_COL below.
"""
from __future__ import annotations

import math
import os
from itertools import combinations
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

COVARIATE_COL = "harm"

RAW_COLS = [
    "prompt_id", "prompt_family", "lexical_pack", "example_rank", "correct_label",
    "clean_correct", "harm", "valid_case", "n_relevant_positions", "cut_found",
    "pos_min_cut_size", "null_relevant_qualify_rate", "null_qualify_rate",
]

# Deliberately NOT imported from custom_experiment.MODEL_SPECS: that module does
# `import torch` at the top level, which would force every pure-pandas stats script here to
# have GPU deps installed just to read a metadata dict. This is a lightweight mirror of the
# scale_num field for every model_key these scripts might see -- keep in sync with
# custom_experiment.py's MODEL_SPECS by hand if a new checkpoint is added there.
MODEL_KEY_SCALE: Dict[str, float] = {
    "qwen_instruct_0_5b": 0.5, "qwen_instruct_1_5b": 1.5, "qwen_instruct_3b": 3.0,
    "qwen_instruct_7b": 7.0, "qwen_base_7b": 7.0, "qwen_instruct_14b": 14.0,
    "gemma2_it_2b": 2.0, "gemma2_it_9b": 9.0, "gemma2_it_27b": 27.0,
    "olmo2_it_7b": 7.0, "olmo2_it_13b": 13.0,
    "qwen3_8b": 8.0, "qwen3_14b": 14.0,
    "mistral_it_7b": 7.0, "mistral_nemo_it": 12.0,
    "llama32_it_1b": 1.0, "llama32_it_3b": 3.0, "llama31_it_8b": 8.0,
    "gemma3_it_4b": 4.0,
    "pythia_410m": 0.41, "pythia_1b": 1.0, "pythia_1_4b": 1.4,
    "pythia_2_8b": 2.8, "pythia_6_9b": 6.9, "pythia_12b": 12.0,
}

# (tag, model_key, pack) cells covering the ORIGINAL ranks 1-60 (1.5/3/7B) and 1-60 (14B,
# tag phase3) plus the ranks-61-120 extension (tag phase2ext, all 4 scales). Identical to
# qwen_ladder_extended_fe.py's CELLS list (kept as the Qwen 4-scale ladder used by the
# "balanced panel" bonus check, independent of whatever model-key pair the caller requests).
BASE_CELLS: List[Tuple[str, str, str]] = [
    ("phase2", "qwen_instruct_1_5b", "pack_a"), ("phase2", "qwen_instruct_1_5b", "pack_b"),
    ("phase2", "qwen_instruct_3b", "pack_a"), ("phase2", "qwen_instruct_3b", "pack_b"),
    ("phase2", "qwen_instruct_7b", "pack_a"), ("phase2", "qwen_instruct_7b", "pack_b"),
    ("phase3", "qwen_instruct_14b", "pack_a"), ("phase3", "qwen_instruct_14b", "pack_b"),
    ("phase2ext", "qwen_instruct_1_5b", "pack_a"), ("phase2ext", "qwen_instruct_1_5b", "pack_b"),
    ("phase2ext", "qwen_instruct_3b", "pack_a"), ("phase2ext", "qwen_instruct_3b", "pack_b"),
    ("phase2ext", "qwen_instruct_7b", "pack_a"), ("phase2ext", "qwen_instruct_7b", "pack_b"),
    ("phase2ext", "qwen_instruct_14b", "pack_a"), ("phase2ext", "qwen_instruct_14b", "pack_b"),
]
BASE_CELLS_SCALES = [MODEL_KEY_SCALE[mk] for mk in ("qwen_instruct_1_5b", "qwen_instruct_3b", "qwen_instruct_7b", "qwen_instruct_14b")]


def cell_path(out_dir: str, tag: str, model_key: str, pack: str) -> str:
    return os.path.join(out_dir, f"{tag}_{model_key}_{pack}_cases.csv")


def load_raw(out_dir: str, cells: Sequence[Tuple[str, str, str]]) -> Tuple[pd.DataFrame, List[str]]:
    """Load every cell that exists on disk. cells: (tag, model_key, pack) tuples. Returns
    (concatenated raw df, missing files). Raw = ALL rows (not filtered to valid_case/
    cut_found) so per-scale attempted/admissible stats can be computed."""
    frames = []
    missing = []
    for tag, model_key, pack in cells:
        fp = cell_path(out_dir, tag, model_key, pack)
        if not os.path.exists(fp):
            missing.append(os.path.basename(fp))
            continue
        d = pd.read_csv(fp)
        cols = [c for c in RAW_COLS if c in d.columns]
        d = d[cols].copy()
        d["scale"] = MODEL_KEY_SCALE[model_key]
        d["pack"] = pack
        d["tag"] = tag
        d["model_key"] = model_key
        frames.append(d)
    if not frames:
        return pd.DataFrame(columns=RAW_COLS + ["scale", "pack", "tag", "model_key"]), missing
    return pd.concat(frames, ignore_index=True), missing


def valid_found(df_raw: pd.DataFrame) -> pd.DataFrame:
    d = df_raw[(df_raw["valid_case"] == True) & (df_raw["cut_found"] == True)].copy()
    d["y"] = d["pos_min_cut_size"].astype(float)
    d["x"] = np.log2(d["scale"])
    return d


def matched_pair_sign_rate(d: pd.DataFrame) -> Dict[str, Any]:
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


def _cluster_robust_ols(X: np.ndarray, y: np.ndarray, clusters: np.ndarray, target_idx: int) -> Dict[str, float]:
    """OLS of y on X (no intercept -- caller must have already demeaned), cluster-robust SE
    (Liang-Zeger sandwich, small-sample G/(G-1) adjustment) for the coefficient at
    target_idx. Returns beta/se/t/p/dof for that single coefficient."""
    XtX = X.T @ X
    XtX_inv = np.linalg.pinv(XtX)
    beta_vec = XtX_inv @ X.T @ y
    resid = y - X @ beta_vec
    G = len(np.unique(clusters))
    meat = np.zeros((X.shape[1], X.shape[1]))
    for c in np.unique(clusters):
        mask = clusters == c
        Xg = X[mask]
        ug = resid[mask]
        score = Xg.T @ ug
        meat += np.outer(score, score)
    sandwich = XtX_inv @ meat @ XtX_inv
    dof = G - 1
    adj = G / (G - 1) if G > 1 else float("nan")
    se_vec = np.sqrt(np.diag(sandwich) * adj) if G > 1 else np.full(X.shape[1], float("nan"))
    beta = float(beta_vec[target_idx])
    se = float(se_vec[target_idx])
    t = beta / se if se and not math.isnan(se) else float("nan")
    pval = float(2 * stats.t.sf(abs(t), dof)) if se and not math.isnan(se) and dof > 0 else float("nan")
    return {"beta": beta, "se": se, "t": t, "p": pval, "dof": int(dof)}


def within_prompt_fe(d_valid_found: pd.DataFrame, scales: Sequence[float],
                      require_all: bool = False, covariate_col: str = None) -> Dict[str, Any]:
    """cut_size ~ log2(scale) + prompt FE, cluster-robust SE by prompt_id, restricted to
    `scales`. If require_all=True, a prompt must be present at EVERY scale in `scales`
    (balanced panel); otherwise it just needs >=2 of them (matched-pair default).
    If covariate_col is given, also demeans that column by prompt and includes it as a
    second regressor -- the reported beta/se/etc are still for the log2(scale) coefficient
    (i.e. the "difficulty-controlled" slope)."""
    d = d_valid_found[d_valid_found["scale"].isin(scales)].copy()
    if d.empty:
        return {"note": "no rows for these scales"}
    counts = d.groupby("prompt_id")["scale"].nunique()
    if require_all:
        matched = counts[counts >= len(set(scales))].index
    else:
        matched = counts[counts >= 2].index
    dm = d[d["prompt_id"].isin(matched)].copy()
    if dm["prompt_id"].nunique() < 3:
        return {"note": "insufficient matched prompts",
                "n_matched_prompts": int(dm["prompt_id"].nunique()), "n_obs": int(len(dm))}
    dm["xw"] = dm["x"] - dm.groupby("prompt_id")["x"].transform("mean")
    dm["yw"] = dm["y"] - dm.groupby("prompt_id")["y"].transform("mean")
    clusters = dm["prompt_id"].to_numpy()
    G = dm["prompt_id"].nunique()

    if covariate_col is None:
        xw = dm["xw"].to_numpy()
        yw = dm["yw"].to_numpy()
        X = xw.reshape(-1, 1)
        fit = _cluster_robust_ols(X, yw, clusters, target_idx=0)
    else:
        dm["cw"] = dm[covariate_col].astype(float) - dm.groupby("prompt_id")[covariate_col].transform("mean")
        X = dm[["xw", "cw"]].to_numpy()
        yw = dm["yw"].to_numpy()
        fit = _cluster_robust_ols(X, yw, clusters, target_idx=0)

    sign_rate = matched_pair_sign_rate(dm)
    return {
        "beta_per_doubling": round(fit["beta"], 4), "cluster_robust_se": round(fit["se"], 4),
        "t": round(fit["t"], 3), "p_value": round(fit["p"], 6), "dof_clusters": fit["dof"],
        "n_matched_prompts": int(G), "n_obs": int(len(dm)),
        "covariate_controlled": covariate_col,
        "matched_pair_sign_rate": sign_rate,
    }


def per_scale_simple_regression(d_valid_found: pd.DataFrame, scales: Sequence[float],
                                 covariate_col: str = COVARIATE_COL) -> Dict[str, Dict[str, float]]:
    """Within EACH scale separately (no prompt FE, no clustering -- one row per case, cases
    are distinct prompts within a scale): OLS of cut_size ~ covariate_col. This is the
    selection-diagnostic regression: if the covariate coefficient is large/significant and
    differs across scales, the matched-pair pool is systematically different-difficulty at
    each scale, which is exactly the Bias-1 selection artifact
    analysis/qwen_ladder_artifact_investigation.md warns about."""
    out = {}
    for s in scales:
        sub = d_valid_found[d_valid_found["scale"] == s]
        n = len(sub)
        if n < 3:
            out[str(s)] = {"note": "n<3", "n": n}
            continue
        cvar = sub[covariate_col].astype(float).to_numpy()
        y = sub["y"].to_numpy()
        X = np.column_stack([np.ones(n), cvar])
        XtX_inv = np.linalg.pinv(X.T @ X)
        beta_vec = XtX_inv @ X.T @ y
        resid = y - X @ beta_vec
        dof = n - 2
        sigma2 = float((resid @ resid) / dof) if dof > 0 else float("nan")
        cov = sigma2 * XtX_inv
        se = math.sqrt(cov[1, 1]) if dof > 0 and cov[1, 1] >= 0 else float("nan")
        beta = float(beta_vec[1])
        t = beta / se if se and not math.isnan(se) else float("nan")
        p = float(2 * stats.t.sf(abs(t), dof)) if dof > 0 and se and not math.isnan(se) else float("nan")
        out[str(s)] = {"beta": round(beta, 4), "se": round(se, 4) if not math.isnan(se) else se,
                        "t": round(t, 3), "p": round(p, 6) if not math.isnan(p) else p, "n": n}
    return out


def per_scale_admission_stats(df_raw: pd.DataFrame, scales: Sequence[float],
                               covariate_col: str = COVARIATE_COL) -> Dict[str, Dict[str, float]]:
    out = {}
    for s in scales:
        sub = df_raw[df_raw["scale"] == s]
        n_att = len(sub)
        n_adm = int((sub["valid_case"] == True).sum())
        clean_acc = float(sub["clean_correct"].mean()) if n_att else math.nan
        mean_dx = float(sub[covariate_col].astype(float).mean()) if n_att else math.nan
        out[str(s)] = {
            "n_attempted": n_att, "n_admissible": n_adm,
            "admission_rate": round(n_adm / n_att, 4) if n_att else math.nan,
            "clean_accuracy": round(clean_acc, 4) if not math.isnan(clean_acc) else clean_acc,
            f"mean_{covariate_col}": round(mean_dx, 4) if not math.isnan(mean_dx) else mean_dx,
        }
    return out


def per_cell_null_stats(df_raw: pd.DataFrame, scales: Sequence[float], packs=("pack_a", "pack_b")) -> Dict[str, Dict[str, Any]]:
    out = {}
    for s in scales:
        for p in packs:
            sub = df_raw[(df_raw["scale"] == s) & (df_raw["pack"] == p)]
            valid = sub[sub["valid_case"] == True]
            found = valid[valid["cut_found"] == True]
            n_found = len(found)
            out[f"{s}/{p}"] = {
                "n_valid": int(len(valid)),
                "cut_found_rate": round(float(valid["cut_found"].mean()), 4) if len(valid) else math.nan,
                "mean_cut_size": round(float(found["pos_min_cut_size"].mean()), 4) if n_found else math.nan,
                "n_found": n_found,
                "null_relevant_qualify_rate_mean": round(float(found["null_relevant_qualify_rate"].mean()), 4) if n_found else math.nan,
                "null_qualify_rate_mean": round(float(found["null_qualify_rate"].mean()), 4) if n_found else math.nan,
                "n_null_backing_rate": n_found,  # each found case's null rate is itself an average over --n-null draws; n here = how many found cases feed the cell mean
            }
    return out


def count_matched_pairs(df_raw: pd.DataFrame, scales: Sequence[float]) -> int:
    d = valid_found(df_raw)
    d = d[d["scale"].isin(scales)]
    if d.empty:
        return 0
    counts = d.groupby("prompt_id")["scale"].nunique()
    return int((counts >= 2).sum())
