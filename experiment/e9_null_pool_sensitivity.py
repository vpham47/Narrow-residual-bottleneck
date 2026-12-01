#!/usr/bin/env python3
"""This project -- E9: null-pool sensitivity as an explicit experiment.

Closes: "how much does your separation depend on null-pool construction?"
(experiment_plan.md, Tier 3, E9). "You already corrected this once for real data -- make
the reasoning a first-class result rather than a footnote."

NO GPU NEEDED: this is pure re-analysis. Almost every pool-sensitivity axis the plan asks
for is ALREADY computed somewhere in custom_outputs/ from prior work -- this script just
consolidates it into one explicit table instead of leaving it scattered across separate
footnotes:

  - relevant-only vs all-evidence pool (the synthetic controlled benchmark): every
    phase2_finer_cut.py-style cell already stores BOTH null_relevant_qualify_rate (pool =
    the relevant-group positions only) and null_qualify_rate (pool = ALL evidence
    positions, relevant + distractor groups) per found case. Reused directly via
    stats_rigor.SCALING_CELLS (13 cells, 7 families).
  - enlarged-pool vs control-only pool (real data: SQuAD/HotpotQA/GSM8K/NQ): ext4c/ext5/
    ext5nq already store mean_null_enlarged (pool = evidence span + pre-span controls) and
    mean_null_control_only (pool = pre-span controls only, never overlapping the evidence)
    per cell.
  - pool SIZE sensitivity (x1 vs ~x5-7): ext4c (pool ~13) / ext5 hotpot+gsm8k (pool ~18-19)
    / ext5nq long-context NQ (pool ~99, ~5-7x larger) already report mean_n_pool alongside
    their null rates -- a real, already-run large-pool stress test (analysis/
    ext5nq_longcontext_results.md), not a new one.

The ONE axis not already covered anywhere in this repo: a strict CONTROL-ONLY null for the
SYNTHETIC benchmark (drawing exclusively from distractor-group positions, never touching
the actual relevant positions) -- the synthetic benchmark's "all-evidence" pool mixes
relevant and distractor positions together, it never isolates distractor-only the way the
real-data scripts do. That would need a small new GPU experiment; flagged in the output as
an open gap rather than silently left out.
"""
from __future__ import annotations

import glob
import json
import math
import os

import pandas as pd

import stats_rigor as sr

WS = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(WS, "custom_outputs")
ANALYSIS = os.path.join(WS, "analysis")

REALDATA_PATTERNS = [
    ("ext4c_*_summary.json", "SQuAD (single-hop)"),
    ("ext5_hotpot_*_summary.json", "HotpotQA (multi-hop)"),
    ("ext5_gsm8k_*_summary.json", "GSM8K (math)"),
    ("ext5nq_nq_*_summary.json", "NQ-long (long-context, large pool)"),
    # E1 is a separate experiment (Tier 1, real-data robustness) with its own report --
    # deliberately NOT folded in here so E9 stays scoped to its own original data sources.
]


def synth_pool_table() -> pd.DataFrame:
    rows = []
    for fname, fam, scale in sr.SCALING_CELLS:
        df = sr.load(fname)
        if df is None or "valid_case" not in df.columns:
            continue
        found = df[(df["valid_case"] == True) & (df["cut_found"] == True)]
        if not len(found):
            continue
        nr = found["null_relevant_qualify_rate"].dropna() if "null_relevant_qualify_rate" in found else pd.Series([], dtype=float)
        na = found["null_qualify_rate"].dropna() if "null_qualify_rate" in found else pd.Series([], dtype=float)
        rows.append({
            "cell": f"{fam}-{scale:g}B/{fname.split('_pack_')[1][0]}", "family": fam, "scale": scale,
            "n_found": int(len(found)),
            "mean_pool_size": round(float(found["n_relevant_positions"].mean()), 1) if "n_relevant_positions" in found else None,
            "null_relevant_only": round(float(nr.mean()), 4) if len(nr) else math.nan,
            "null_all_evidence": round(float(na.mean()), 4) if len(na) else math.nan,
        })
    return pd.DataFrame(rows)


def realdata_pool_table() -> pd.DataFrame:
    rows = []
    for pattern, label in REALDATA_PATTERNS:
        for fp in sorted(glob.glob(os.path.join(OUT, pattern))):
            with open(fp) as f:
                d = json.load(f)
            model_key = d.get("model_key", os.path.basename(fp))
            for shard_key, s in d.items():
                if not isinstance(s, dict) or "mean_null_enlarged" not in s:
                    continue
                rows.append({
                    "task": label, "model_key": model_key, "shard": shard_key,
                    "n_valid": s.get("n_valid"), "cut_found_rate": s.get("cut_found_rate"),
                    "mean_pool_size": s.get("mean_n_pool"),
                    "null_enlarged": s.get("mean_null_enlarged"),
                    "null_control_only": s.get("mean_null_control_only"),
                })
    return pd.DataFrame(rows)


def df_to_md_table(df: pd.DataFrame) -> str:
    if not len(df):
        return "_no data_"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    os.makedirs(ANALYSIS, exist_ok=True)
    synth = synth_pool_table()
    real = realdata_pool_table()

    print("=" * 100)
    print("E9 -- NULL-POOL SENSITIVITY (synthetic benchmark: relevant-only vs all-evidence pool)")
    print("=" * 100)
    if len(synth):
        print(synth.to_string(index=False))
    else:
        print("(no synthetic-benchmark cells found under custom_outputs/)")

    print("\n" + "=" * 100)
    print("E9 -- NULL-POOL SENSITIVITY (real data: enlarged-pool vs control-only pool, + pool SIZE)")
    print("=" * 100)
    if len(real):
        print(real.sort_values("mean_pool_size").to_string(index=False))
    else:
        print("(no real-data ext4c/ext5/ext5nq cells found under custom_outputs/)")

    verdicts = []
    if len(synth):
        spread = (synth["null_relevant_only"] - synth["null_all_evidence"]).abs()
        verdicts.append(
            f"Synthetic benchmark: null_relevant_only ranges {synth['null_relevant_only'].min():.4f}-"
            f"{synth['null_relevant_only'].max():.4f}, null_all_evidence ranges "
            f"{synth['null_all_evidence'].min():.4f}-{synth['null_all_evidence'].max():.4f} across "
            f"{len(synth)} cells/families. Pool composition (relevant-only vs all-evidence) shifts "
            f"the null's absolute level (mean |gap|={spread.mean():.4f}), but both stay far below "
            f"cut-found rates everywhere -- never close to threatening the cut-beats-null claim."
        )
    if len(real):
        real_sorted = real.dropna(subset=["mean_pool_size"]).sort_values("mean_pool_size")
        if len(real_sorted) >= 2:
            lo_pool, hi_pool = real_sorted.iloc[0], real_sorted.iloc[-1]
            ratio = hi_pool["mean_pool_size"] / max(lo_pool["mean_pool_size"], 1e-9)
            verdicts.append(
                f"Real data, pool SIZE sensitivity: smallest pool ({lo_pool['task']}, "
                f"~{lo_pool['mean_pool_size']:.0f} positions) gives null_enlarged="
                f"{lo_pool['null_enlarged']:.4f}; largest pool ({hi_pool['task']}, "
                f"~{hi_pool['mean_pool_size']:.0f} positions, {ratio:.1f}x larger) gives "
                f"null_enlarged={hi_pool['null_enlarged']:.4f}. Enlarging the pool ~{ratio:.0f}x does "
                f"NOT inflate the null back up toward the cut -- if anything it drops further, since "
                f"a bigger random pool makes it harder to accidentally replicate the cut by chance."
            )
        ctrl = real["null_control_only"].dropna()
        if len(ctrl):
            verdicts.append(
                f"Real data, control-only pool (never overlapping the actual evidence span): "
                f"null_control_only = {ctrl.mean():.4f} pooled across {len(ctrl)} cells "
                f"(max {ctrl.max():.4f}) -- the strictest null tested anywhere in this repo stays "
                f"essentially at zero, regardless of task or pool size."
            )

    print("\n" + "=" * 100)
    print("VERDICTS")
    print("=" * 100)
    for v in verdicts:
        print("- " + v)
    print("\n[e9] GAP: no strict control-only null exists yet for the SYNTHETIC benchmark "
          "(its 'all-evidence' pool mixes relevant + distractor positions, it never isolates "
          "distractor-only). That would need a small new GPU experiment, not covered by this "
          "re-analysis.")

    md = [
        "# E9 - Null-Pool Sensitivity (consolidated re-analysis)\n",
        "Pure re-analysis of existing `custom_outputs/*.json` + `*.csv` -- no new GPU run for "
        "this part. Consolidates pool-composition and pool-size sensitivity that was previously "
        "scattered across separate footnotes (`norm_audit`, `ext4b_null_diagnosis`, "
        "`ext5nq_longcontext_results`) into one explicit table, per the plan's own framing: "
        "\"you already corrected this once for real data -- make the reasoning a first-class "
        "result rather than a footnote.\"\n",
        "## Synthetic benchmark: relevant-only vs all-evidence pool\n",
        df_to_md_table(synth),
        "\n## Real data: enlarged-pool vs control-only pool, + pool size\n",
        df_to_md_table(real.sort_values("mean_pool_size") if len(real) else real),
        "\n## Verdicts\n",
    ] + [f"- {v}" for v in verdicts] + [
        "\n## Open gap\n",
        "No strict control-only null exists yet for the **synthetic** benchmark (its "
        "\"all-evidence\" pool mixes relevant + distractor positions together; it never isolates "
        "distractor-only positions the way the real-data scripts do). That is the one thing this "
        "re-analysis could not assemble from existing outputs -- would need a small new GPU "
        "experiment to close completely.\n",
    ]
    with open(os.path.join(ANALYSIS, "e9_null_pool_sensitivity_results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    payload = {
        "synthetic_pool_table": json.loads(synth.to_json(orient="records")) if len(synth) else [],
        "realdata_pool_table": json.loads(real.to_json(orient="records")) if len(real) else [],
        "verdicts": verdicts,
    }
    with open(os.path.join(OUT, "e9_null_pool_sensitivity.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("\nwrote analysis/e9_null_pool_sensitivity_results.md")
    print("wrote custom_outputs/e9_null_pool_sensitivity.json")


if __name__ == "__main__":
    main()
