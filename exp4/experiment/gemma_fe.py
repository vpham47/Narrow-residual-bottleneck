#!/usr/bin/env python3
"""Within-prompt fixed-effect scaling slope for the Gemma2 family (2b vs 9b),
the second-family replication of the capability-scaling law. Same estimator as the
Qwen ladder: cut_size ~ log2(scale) with prompt fixed effects, cluster-robust SE
by prompt. Uses the gemladder_* per-case CSVs."""
import os, math, json
import numpy as np, pandas as pd
from scipy import stats

WS = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(WS, "custom_outputs")
CELLS = [
    ("gemladder_gemma2_it_2b_pack_a_cases.csv", 2.0),
    ("gemladder_gemma2_it_2b_pack_b_cases.csv", 2.0),
    ("gemladder_gemma2_it_9b_pack_a_cases.csv", 9.0),
    ("gemladder_gemma2_it_9b_pack_b_cases.csv", 9.0),
]
frames = []
for f, scale in CELLS:
    p = os.path.join(OUT, f)
    if not os.path.exists(p):
        print("MISSING", f); continue
    d = pd.read_csv(p)
    v = d[(d["valid_case"] == True) & (d["cut_found"] == True)].copy()
    v["scale"] = scale
    frames.append(v[["prompt_id", "scale", "pos_min_cut_size"]])
d = pd.concat(frames, ignore_index=True)
d["x"] = np.log2(d["scale"]); d["y"] = d["pos_min_cut_size"].astype(float)
counts = d.groupby("prompt_id")["scale"].nunique()
matched = counts[counts >= 2].index
d = d[d["prompt_id"].isin(matched)].copy()
if d["prompt_id"].nunique() < 3:
    print(json.dumps({"note": "insufficient matched prompts",
                      "n_matched_prompts": int(d["prompt_id"].nunique()), "n_obs": int(len(d))}, indent=2))
    raise SystemExit(0)
d["xw"] = d["x"] - d.groupby("prompt_id")["x"].transform("mean")
d["yw"] = d["y"] - d.groupby("prompt_id")["y"].transform("mean")
xw = d["xw"].to_numpy(); yw = d["yw"].to_numpy()
denom = float((xw * xw).sum())
beta = float((xw * yw).sum() / denom)
resid = yw - beta * xw
clusters = d["prompt_id"].to_numpy()
meat = sum(float((xw[clusters == c] * resid[clusters == c]).sum()) ** 2 for c in np.unique(clusters))
G = len(np.unique(clusters)); bread = 1.0 / denom
se = math.sqrt(bread * meat * bread * (G / (G - 1)))
dof = G - 1; t = beta / se if se else float("nan")
pval = float(2 * stats.t.sf(abs(t), dof)) if se else float("nan")
by = d.groupby("scale")["y"].mean().to_dict()
res = {"family": "Gemma2", "scales": "2B vs 9B",
       "beta_per_doubling": round(beta, 4), "cluster_robust_se": round(se, 4),
       "t": round(t, 3), "p_value": round(pval, 6),
       "n_matched_prompts": int(G), "n_obs": int(len(d)),
       "mean_cut_size_by_scale": {str(k): round(v, 3) for k, v in by.items()}}
json.dump(res, open(os.path.join(WS, "analysis", "gemma_fe.json"), "w"), indent=2)
print(json.dumps(res, indent=2))
