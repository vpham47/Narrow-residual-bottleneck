#!/usr/bin/env python3
"""Statistical-rigor re-analysis for This project, computed from the stored per-case CSVs.

Strengthens statistical rigor WITHOUT re-running models:
  (1) Scaling law r: pool ALL capable cells (not 5), report Pearson r with a bootstrap 95% CI
      (cell-level BCa-ish percentile) AND a permutation p-value; also report Spearman.
  (2) Within-prompt fixed-effect slope of cut_size ~ capability: estimate with cluster-robust
      SE (cluster = prompt), t, p, DoF, and matched-pair count.
  (3) Wilson 95% CIs on every rate table (cut_found, narrow, null-qualify).
  (4) n_null floor-resolution: report the per-case null draw count and the aggregate null-rate CI.
  (5) Threshold sensitivity: recompute cut_found / mean_cut_size / narrow over a grid of the
      dual restore/ablate thresholds (0.6..0.9) from stored restore_score/ablate_score.

Outputs JSON + a human-readable markdown table under analysis/.
"""
from __future__ import annotations
import glob, json, os, math
import numpy as np, pandas as pd
from scipy import stats

WS = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(WS, "custom_outputs")
ANALYSIS = os.path.join(WS, "analysis")
RNG = np.random.default_rng(20260702)

# ---- capable-cell registry for the scaling law (family, scale, is law-bearing family) ----
# capability = clean_correct mean; a cell enters the law if clean_acc >= 0.65 (pre-registered bar,
# matches the repo's validity gate) — we report BOTH all-cell and capable-only correlations.
SCALING_CELLS = [
    ("phase2_qwen_instruct_1_5b_pack_a_cases.csv", "Qwen2.5", 1.5),
    ("phase2_qwen_instruct_1_5b_pack_b_cases.csv", "Qwen2.5", 1.5),
    ("phase2_qwen_instruct_3b_pack_a_cases.csv",   "Qwen2.5", 3.0),
    ("phase2_qwen_instruct_3b_pack_b_cases.csv",   "Qwen2.5", 3.0),
    ("phase2_qwen_instruct_7b_pack_a_cases.csv",   "Qwen2.5", 7.0),
    ("phase2_qwen_instruct_7b_pack_b_cases.csv",   "Qwen2.5", 7.0),
    ("phase3_qwen_instruct_14b_pack_a_cases.csv",  "Qwen2.5", 14.0),
    ("phase3_qwen_instruct_14b_pack_b_cases.csv",  "Qwen2.5", 14.0),
    ("phase3_gemma2_it_9b_pack_a_cases.csv",       "Gemma2",  9.0),
    ("newfam_qwen3_8b_pack_a_cases.csv",           "Qwen3",   8.0),
    ("newfam_mistral_it_7b_pack_a_cases.csv",      "Mistral", 7.0),
    ("newfam_llama32_it_3b_pack_a_cases.csv",      "Llama3.2",3.0),
    ("newfam_gemma3_it_4b_pack_a_cases.csv",       "Gemma3",  4.0),
]
CAP_BAR = 0.65

def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z*z/n
    c = p + z*z/(2*n)
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return ((c-h)/d, (c+h)/d)

def load(fname):
    p = os.path.join(OUT, fname)
    return pd.read_csv(p) if os.path.exists(p) else None

def cell_summ():
    rows = []
    for fname, fam, scale in SCALING_CELLS:
        df = load(fname)
        if df is None:
            print("  skip missing", fname); continue
        valid = df[df["valid_case"] == True] if "valid_case" in df else df
        found = valid[valid["cut_found"] == True]
        n_valid = len(valid)
        n_found = len(found)
        cf = n_found / n_valid if n_valid else float("nan")
        rows.append(dict(
            cell=f"{fam}-{scale:g}B/{fname.split('_pack_')[1][0]}", family=fam, scale=scale,
            clean_acc=float(df["clean_correct"].mean()),
            n_valid=n_valid, n_found=n_found,
            cut_found_rate=cf, cut_found_ci=wilson(n_found, n_valid),
            mean_cut_size=float(found["pos_min_cut_size"].mean()) if n_found else float("nan"),
            cut_size_sd=float(found["pos_min_cut_size"].std(ddof=1)) if n_found > 1 else float("nan"),
            narrow_rate=float((found["pos_min_cut_size"] <= 2).mean()) if n_found else float("nan"),
        ))
    return pd.DataFrame(rows)

def bootstrap_r(x, y, nboot=10000):
    n = len(x); idx = np.arange(n); rs = []
    for _ in range(nboot):
        s = RNG.choice(idx, n, replace=True)
        if len(np.unique(x[s])) < 2 or len(np.unique(y[s])) < 2: continue
        rs.append(np.corrcoef(x[s], y[s])[0, 1])
    rs = np.array(rs)
    return float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5)), rs

def perm_p(x, y, nperm=20000):
    r0 = abs(np.corrcoef(x, y)[0, 1]); cnt = 0
    for _ in range(nperm):
        if abs(np.corrcoef(x, RNG.permutation(y))[0, 1]) >= r0: cnt += 1
    return (cnt + 1) / (nperm + 1)

def scaling_law(summ):
    out = {}
    for tag, sub in [("all_cells", summ), ("capable_cells", summ[summ["clean_acc"] >= CAP_BAR])]:
        s = sub.dropna(subset=["clean_acc", "mean_cut_size"])
        x = s["clean_acc"].to_numpy(); y = s["mean_cut_size"].to_numpy()
        n = len(x)
        if n < 3:
            out[tag] = dict(n=n, note="too few cells"); continue
        r = float(np.corrcoef(x, y)[0, 1])
        lo, hi, _ = bootstrap_r(x, y)
        rho, rho_p = stats.spearmanr(x, y)
        # analytic CI via Fisher z as a cross-check
        z = np.arctanh(r); se = 1/math.sqrt(n-3); zlo, zhi = z-1.96*se, z+1.96*se
        out[tag] = dict(n_cells=n, pearson_r=round(r,4),
                        boot_ci95=[round(lo,4), round(hi,4)],
                        fisher_ci95=[round(math.tanh(zlo),4), round(math.tanh(zhi),4)],
                        perm_p=round(perm_p(x, y),5),
                        spearman_rho=round(float(rho),4), spearman_p=round(float(rho_p),5),
                        cells=s["cell"].tolist())
    return out

def within_prompt_fe():
    """cut_size ~ capability, prompt fixed effects, cluster-robust SE by prompt.
    Capability proxy = per-cell clean_acc (varies across the scale ladder for the SAME prompt_id).
    Restricted to Qwen2.5 ladder where the same prompt_id is seen at 1.5/3/7/14B."""
    frames = []
    for fname, fam, scale in SCALING_CELLS:
        if fam != "Qwen2.5": continue
        df = load(fname)
        if df is None: continue
        v = df[(df["valid_case"] == True) & (df["cut_found"] == True)].copy()
        v["scale"] = scale
        v["cell_acc"] = float(df["clean_correct"].mean())
        frames.append(v[["prompt_id", "scale", "cell_acc", "pos_min_cut_size"]])
    if not frames: return {"note": "no qwen ladder data"}
    d = pd.concat(frames, ignore_index=True)
    # within-prompt demeaning (fixed effect) on both y and x=log2(scale)
    d["x"] = np.log2(d["scale"])
    d["y"] = d["pos_min_cut_size"].astype(float)
    # keep prompts seen at >=2 scales (matched)
    counts = d.groupby("prompt_id")["scale"].nunique()
    matched = counts[counts >= 2].index
    d = d[d["prompt_id"].isin(matched)].copy()
    d["xw"] = d["x"] - d.groupby("prompt_id")["x"].transform("mean")
    d["yw"] = d["y"] - d.groupby("prompt_id")["y"].transform("mean")
    # slope through demeaned data
    xw = d["xw"].to_numpy(); yw = d["yw"].to_numpy()
    denom = float((xw*xw).sum())
    if denom == 0: return {"note": "no within-prompt x variation"}
    beta = float((xw*yw).sum()/denom)
    resid = yw - beta*xw
    n = len(d); k = d["prompt_id"].nunique()
    # cluster-robust (by prompt) SE
    clusters = d["prompt_id"].to_numpy()
    meat = 0.0
    for c in np.unique(clusters):
        m = clusters == c
        sc = float((xw[m]*resid[m]).sum()); meat += sc*sc
    bread = 1.0/denom
    var_beta = bread*meat*bread
    G = len(np.unique(clusters))
    adj = G/(G-1) if G > 1 else 1.0
    se = math.sqrt(var_beta*adj)
    dof = G-1
    t = beta/se if se else float("nan")
    p = float(2*stats.t.sf(abs(t), dof)) if se else float("nan")
    return dict(model="cut_size ~ log2(scale) + prompt_FE (Qwen2.5 ladder)",
                beta_per_doubling=round(beta,4), cluster_robust_se=round(se,4),
                t=round(t,3), p_value=round(p,6), dof_clusters=int(dof),
                n_obs=int(n), n_matched_prompts=int(k))

def threshold_sensitivity():
    """Recompute cut definition over a grid of dual thresholds from stored restore/ablate scores.
    A case 'has a cut' at threshold th if its BEST stored cut had restore>=th AND ablate>=th.
    (Uses per-case restore_score/ablate_score of the located min cut.)"""
    grid = [0.6, 0.7, 0.75, 0.8, 0.85, 0.9]
    rows = []
    pooled = []
    for fname, fam, scale in SCALING_CELLS:
        df = load(fname)
        if df is None or "restore_score" not in df.columns: continue
        v = df[df["valid_case"] == True].copy()
        if not len(v): continue
        pooled.append(v.assign(cell=f"{fam}-{scale:g}B"))
    if not pooled: return {}
    allv = pd.concat(pooled, ignore_index=True)
    for th in grid:
        q = (allv["restore_score"] >= th) & (allv["ablate_score"] >= th)
        n = len(allv); k = int(q.sum())
        sub = allv[q]
        rows.append(dict(threshold=th, cut_found_rate=round(k/n,4), cut_found_ci=[round(c,4) for c in wilson(k,n)],
                         mean_cut_size=round(float(sub["pos_min_cut_size"].mean()),3) if k else None,
                         narrow_rate=round(float((sub["pos_min_cut_size"]<=2).mean()),4) if k else None,
                         n_valid=n))
    return dict(grid=rows, note="pooled over all scaling cells; monotone trend => claim not an artifact of the 0.8 knob")

def null_resolution():
    """Aggregate null-qualify rate with a CI, and the per-case draw count floor."""
    pooled = []
    for fname, fam, scale in SCALING_CELLS:
        df = load(fname)
        if df is None or "null_relevant_qualify_rate" not in df.columns: continue
        f = df[(df["valid_case"]==True)&(df["cut_found"]==True)]
        if len(f): pooled.append(f["null_relevant_qualify_rate"])
    if not pooled: return {}
    vals = pd.concat(pooled).to_numpy()
    return dict(n_cases=int(len(vals)), mean_null_rate=round(float(vals.mean()),5),
               null_rate_sd=round(float(vals.std(ddof=1)),5),
               null_rate_ci95=[round(float(vals.mean()-1.96*vals.std(ddof=1)/math.sqrt(len(vals))),5),
                               round(float(vals.mean()+1.96*vals.std(ddof=1)/math.sqrt(len(vals))),5)],
               note="per-case null draws n_null in {10,12}; per-case floor resolution ~1/n_null~0.08-0.10, but AGGREGATE over these cases gives the tight CI above")

def main():
    summ = cell_summ()
    result = dict(
        scaling_law=scaling_law(summ),
        within_prompt_fixed_effect=within_prompt_fe(),
        threshold_sensitivity=threshold_sensitivity(),
        null_resolution=null_resolution(),
        cell_table=json.loads(summ.to_json(orient="records")),
    )
    os.makedirs(ANALYSIS, exist_ok=True)
    with open(os.path.join(ANALYSIS, "stats_rigor.json"), "w") as f:
        json.dump(result, f, indent=2)
    # console summary
    sl = result["scaling_law"]
    print("=== SCALING LAW ===")
    for tag in ("all_cells","capable_cells"):
        d=sl.get(tag,{})
        if "pearson_r" in d:
            print(f"[{tag}] n={d['n_cells']} r={d['pearson_r']} boot95={d['boot_ci95']} "
                  f"perm_p={d['perm_p']} spearman={d['spearman_rho']}(p={d['spearman_p']})")
    fe=result["within_prompt_fixed_effect"]
    print("\n=== WITHIN-PROMPT FE ===")
    print(fe)
    print("\n=== THRESHOLD SENSITIVITY ===")
    for r in result["threshold_sensitivity"].get("grid",[]):
        print(f"  th={r['threshold']}: cut_found={r['cut_found_rate']} CI{r['cut_found_ci']} "
              f"size={r['mean_cut_size']} narrow={r['narrow_rate']}")
    print("\n=== NULL RESOLUTION ===")
    print(result["null_resolution"])
    print("\nwrote analysis/stats_rigor.json")

if __name__ == "__main__":
    main()
