"""Round-2 summary -> $R1_OUT/R1_ROUND2.md (+ R1_ROUND2.json). CPU only.

  A. Paper's layer (round-1 exp1 cases) with the integrated-gradients row replaced by the
     converged 256-step rerun (exp1b). Steering column removed (0 by construction).
  B. Same cases, post hoc: only cases whose cut has >= 3 positions (evidence already spread
     beyond the two decision tokens). Labelled post hoc: the subset is defined by the cut.
  C. Deeper layer inside the band (exp1deep), where the evidence starts to spread to adjacent
     tokens: does the ranking-based selection still find a qualifying set?
Ends with the RISK FLAGS for everything above.
"""
from __future__ import annotations

import copy
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List

import r1_common as rc
import r1_summarize as S

S.SHOW_STEER = False
OUT = rc.OUT_DIR


def merge_ig(recs: List[Dict[str, Any]], tag: str, cell: str) -> List[Dict[str, Any]]:
    path = OUT / f"exp1b_{tag}_{cell}.jsonl"
    if not path.exists():  # IG already computed in the run itself (e.g. exp1deep with --ig-steps 256)
        return [copy.deepcopy(r) for r in recs]
    ig = {r["prompt_id"]: r for r in rc.jsonl_read(path)}
    out = []
    for r in recs:
        r = copy.deepcopy(r)
        if r.get("cut_found"):
            g = ig.get(r["prompt_id"])
            r["in_sample"].pop("ig_counterfactual", None)
            for h in r.get("held_out", []):
                h.get("sets", {}).pop("ig_counterfactual", None)
            if g is not None:
                r["in_sample"]["ig_counterfactual"] = g["in_sample"]
                for h in r.get("held_out", []):
                    hh = g["held_out"].get(str(h.get("cf_index")))
                    if h.get("status") == "ok" and hh is not None:
                        h["sets"]["ig_counterfactual"] = hh
                r["ig_completeness_err"] = g["completeness_err"]
                r["ig_rel_err"] = g["rel_err"]
            else:
                r.pop("ig_completeness_err", None)
        out.append(r)
    return out


def ig_convergence(cell: str, recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    rel = [r["ig_rel_err"] for r in recs if r.get("ig_rel_err") is not None]
    if not rel:
        S.p(f"IG convergence for {cell}: relative error not recorded (see absolute error in the sanity line)")
        S.p()
        return {}
    med = statistics.median(rel)
    ok = sum(1 for x in rel if x <= 0.10) / len(rel)
    S.p(f"IG (256 steps) convergence for {cell}: median relative completeness error {med:.3f}; "
        f"cases within 10% of exact: {ok:.2f} (n={len(rel)})")
    S.p()
    if med > 0.10:
        S.FLAGS.append(f"[round2 {cell}] IG still not converged (median relative error {med:.2f}); report the IG "
                       "row with this caveat or omit IG.")
    return {"median_rel_err": med, "share_within_10pct": ok, "n": len(rel)}


def section(title: str, tag: str) -> Dict[str, Any]:
    S.p(f"## {title}")
    S.p()
    data = S.cells(tag)
    if not data:
        S.p(f"_missing: no {tag}_*.jsonl outputs_")
        S.p()
        return {}
    res: Dict[str, Any] = {}
    pooled: List[Dict[str, Any]] = []
    for cell, recs in data.items():
        m = merge_ig(recs, tag, cell)
        if m and m[0].get("layer_idx") is not None:
            S.p(f"_{cell}: layer {m[0]['layer_idx']} of {m[0].get('n_layers')}_")
            S.p()
        pooled += m
        res[cell] = {"table": S.exp1_tables(f"{cell} ({tag})", m), "ig": ig_convergence(cell, m)}
    if len(data) > 1:
        res["POOLED"] = {"table": S.exp1_tables(f"POOLED ({tag})", pooled)}
    res["_pooled_records"] = pooled
    return res


def main() -> None:
    S.p("# Integrated gradients (256 steps) and deeper-layer checks")
    S.p()
    results: Dict[str, Any] = {}
    a = section("A. Paper's layer, integrated gradients re-scored with 256 steps", "exp1")
    pooled = a.pop("_pooled_records", [])
    results["A_mid_layer"] = a
    S.p("## B. Post hoc, paper's layer: only cases whose cut has 3 or more positions")
    S.p()
    S.p("The subset is defined by the cut itself, so read the HELD-OUT column, not the in-sample one.")
    S.p()
    wide = [r for r in pooled if r.get("cut_found") and r.get("cut_size", 0) >= 3]
    if wide:
        results["B_wide_cuts"] = S.exp1_tables("POOLED, cut size >= 3", wide)
    else:
        S.p("_no such cases_")
        S.p()
    c = section("C. Deeper layer inside the band (evidence starting to spread)", "exp1deep")
    c.pop("_pooled_records", None)
    results["C_deep_layer"] = c
    S.p("## RISK FLAGS (read before quoting any number)")
    S.p()
    for fl in S.FLAGS or ["none raised"]:
        S.p(f"- {fl}")
    S.p()
    rc.ensure_out()
    (OUT / "R1_ROUND2.md").write_text("\n".join(S.LINES), encoding="utf-8")
    (OUT / "R1_ROUND2.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print("\n".join(S.LINES))
    print(f"\n[round2] wrote {OUT / 'R1_ROUND2.md'}")


if __name__ == "__main__":
    main()
