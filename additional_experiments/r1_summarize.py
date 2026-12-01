"""Summarize every held-out-run experiment into $R1_OUT/R1_RESULTS.md (+ R1_RESULTS.json).

Pure CPU; reads only the jsonl/json files the experiments wrote. Safe to run at any time
(missing experiments are reported as missing). The RISK FLAGS section at the end lists checks
on the results.
"""
from __future__ import annotations

import glob
import json
import math
import os
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
from typing import Any, Dict, List

import r1_common as rc

OUT = rc.OUT_DIR
SHOW_STEER = True  # round 2 turns this off: the steering metric is 0 by construction for the ground truth
LINES: List[str] = []
RESULTS: Dict[str, Any] = {}
FLAGS: List[str] = []

NICE = {
    "dual_cut": "Dual cut (ours)",
    "logical_set": "Ground-truth set (reference)",
    "act_patch_min": "Activation patching, min(restore, ablate) per position",
    "act_patch_restore": "Activation patching, restore per position",
    "act_patch_ablate": "Activation patching, ablate per position",
    "greedy_restore_only": "Greedy sufficiency-only search",
    "greedy_ablate_only": "Greedy necessity-only search",
    "atp_noising": "Attribution patching (noising)",
    "atp_denoising": "Attribution patching (denoising)",
    "ig_counterfactual": "Integrated gradients (counterfactual baseline)",
    "grad_x_input": "Gradient x input",
    "token_swap_loo": "Leave-one-out token swap (input)",
    "random": "Random, same size (null)",
}
ORDER = ["dual_cut", "act_patch_min", "act_patch_restore", "act_patch_ablate", "greedy_restore_only",
         "greedy_ablate_only", "atp_noising", "atp_denoising", "ig_counterfactual", "grad_x_input",
         "token_swap_loo", "random", "logical_set"]


def p(s: str = "") -> None:
    LINES.append(s)


def fmt(x, nd=3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def ci(t) -> str:
    m, lo, hi = t
    return f"{fmt(m)} [{fmt(lo)}, {fmt(hi)}]"


def cells(prefix: str) -> Dict[str, List[Dict[str, Any]]]:
    out = {}
    for f in sorted(glob.glob(str(OUT / f"{prefix}_*.jsonl"))):
        name = Path(f).stem[len(prefix) + 1:]
        out[name] = [r for r in rc.jsonl_read(Path(f)) if r.get("valid")]
    return out


# ----------------------------------------------------------------------------- exp1

def summarize_exp1() -> None:
    data = cells("exp1")
    p("## Experiment 1: the cut versus causally identified and attribution-selected sets")
    p()
    if not data:
        p("_missing: no exp1 outputs found_")
        p()
        return
    pooled: List[Dict[str, Any]] = []
    res: Dict[str, Any] = {}
    for cell, recs in data.items():
        pooled += recs
        res[cell] = exp1_tables(cell, recs)
    if len(data) > 1:
        res["POOLED"] = exp1_tables("POOLED (all cells)", pooled)
    RESULTS["exp1"] = res


def exp1_tables(cell: str, recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    found = [r for r in recs if r.get("cut_found")]
    nv, nf = len(recs), len(found)
    n_log = sum(1 for r in found if r.get("cut_equals_logical"))
    refs = [r for r in found if r.get("ref_match") is not None]
    n_ref = sum(1 for r in refs if r["ref_match"])
    p(f"### {cell}")
    p()
    p(f"valid {nv}; cut found {nf} ({ci(rc.wilson(nf, nv))}); mean size "
      f"{fmt(sum(r['cut_size'] for r in found) / max(nf, 1), 2)}; "
      f"cut equals ground truth {n_log}/{nf} ({ci(rc.wilson(n_log, nf))}); "
      f"reproduces the submission's cut on {n_ref}/{len(refs)} cases with a reference")
    p()
    out: Dict[str, Any] = {"n_valid": nv, "n_found": nf, "cut_equals_truth": rc.wilson(n_log, nf),
                           "ref_reproduction": rc.wilson(n_ref, len(refs))}
    if refs and n_ref / len(refs) < 0.9:
        FLAGS.append(f"[exp1 {cell}] cut reproduces the submission's cut on only {n_ref}/{len(refs)} cases "
                     f"(numerical drift on this GPU/library?). Report exp1 numbers as a new run, not as the paper's.")
    methods = [m for m in ORDER if m != "random" and any(m in r.get("in_sample", {}) for r in found)]
    table = {}
    for m in methods:
        rows = [r for r in found if m in r["in_sample"]]
        n = len(rows)
        rec_truth = sum(1 for r in rows if r["in_sample"][m]["equals_logical"])
        ins = sum(1 for r in rows if r["in_sample"][m]["pass"])
        suff_only = sum(1 for r in rows if r["in_sample"][m]["sufficient"] and not r["in_sample"][m]["necessary"])
        nec_only = sum(1 for r in rows if r["in_sample"][m]["necessary"] and not r["in_sample"][m]["sufficient"])
        ho, st, st_c = [], [], []
        for r in rows:
            oks = [h for h in r["held_out"] if h.get("status") == "ok" and m in h.get("sets", {})]
            if oks:
                ho.append(sum(h["sets"][m]["pass"] for h in oks) / len(oks))
                st.append(sum(h["sets"][m]["steer_to_cf_answer"] for h in oks) / len(oks))
                okc = [h for h in oks if h.get("cf_model_correct")]
                if okc:
                    st_c.append(sum(h["sets"][m]["steer_to_cf_answer"] for h in okc) / len(okc))
        table[m] = {"n": n, "truth": rc.wilson(rec_truth, n), "in_sample": rc.wilson(ins, n),
                    "held_out": rc.bootstrap_mean(ho), "steer": rc.bootstrap_mean(st),
                    "steer_cf_correct": rc.bootstrap_mean(st_c),
                    "suff_only": suff_only / n if n else math.nan, "nec_only": nec_only / n if n else math.nan,
                    "n_heldout_cases": len(ho)}
    # random reference
    rnd_truth = []
    for r in found:
        k, L, tsz = r["cut_size"], r["pool_size"], len(r["logical_set"])
        rnd_truth.append((1.0 / comb(L, k)) if (k == tsz and L >= k) else 0.0)
    rho = [sum(h["random_pass"] for h in r["held_out"] if h.get("status") == "ok" and "random_pass" in h)
           / max(1, sum(1 for h in r["held_out"] if h.get("status") == "ok" and "random_pass" in h))
           for r in found if any(h.get("status") == "ok" and "random_pass" in h for h in r["held_out"])]
    rst = [sum(h["random_steer"] for h in r["held_out"] if h.get("status") == "ok" and "random_steer" in h)
           / max(1, sum(1 for h in r["held_out"] if h.get("status") == "ok" and "random_steer" in h))
           for r in found if any(h.get("status") == "ok" and "random_steer" in h for h in r["held_out"])]
    ins_null = [r["in_sample_random_null"] for r in found if r.get("in_sample_random_null") is not None]
    table["random"] = {"n": nf, "truth": (sum(rnd_truth) / max(nf, 1), math.nan, math.nan),
                       "in_sample": rc.bootstrap_mean(ins_null), "held_out": rc.bootstrap_mean(rho),
                       "steer": rc.bootstrap_mean(rst), "steer_cf_correct": (math.nan,) * 3,
                       "suff_only": math.nan, "nec_only": math.nan, "n_heldout_cases": len(rho)}
    st_h = " steers to the held-out CF's answer |" if SHOW_STEER else ""
    p("| Selection rule (size matched to the cut) | recovers ground truth | passes dual, selection CF (in-sample) "
      f"| passes dual, HELD-OUT CFs |{st_h} sufficient only | necessary only |")
    p("|---|---|---|---|" + ("---|" if SHOW_STEER else "") + "---|---|")
    for m in [x for x in ORDER if x in table]:
        t = table[m]
        truth = fmt(t["truth"][0]) + (" (expected by chance)" if m == "random" else "")
        st_v = f" {ci(t['steer'])} |" if SHOW_STEER else ""
        p(f"| {NICE[m]} | {truth} | {fmt(t['in_sample'][0])} | {ci(t['held_out'])} |{st_v} "
          f"{fmt(t['suff_only'], 2)} | {fmt(t['nec_only'], 2)} |")
    p()
    ho_cases = table.get("dual_cut", {}).get("n_heldout_cases", 0)
    n_cf_ok = sum(1 for r in found for h in r["held_out"] if h.get("status") == "ok")
    n_cf_all = sum(len(r["held_out"]) for r in found)
    p(f"held-out counterfactuals: {n_cf_ok}/{n_cf_all} admissible, over {ho_cases} cases. "
      "Held-out columns are mean per-case rates with bootstrap 95% CIs.")
    errs = [r.get("embeds_path_max_prob_diff") for r in found if r.get("embeds_path_max_prob_diff") is not None]
    ig = sorted(r.get("ig_completeness_err") for r in found if r.get("ig_completeness_err") is not None)
    if errs:
        p(f"sanity: inputs_embeds vs input_ids max prob diff (max over cases) {fmt(max(errs), 4)}; "
          f"IG completeness error (median) {fmt(ig[len(ig)//2] if ig else math.nan, 3)}")
        if max(errs) > 0.02:
            FLAGS.append(f"[exp1 {cell}] inputs_embeds path differs from input_ids path by {max(errs):.3f} in prob: "
                         "gradient baselines may be slightly miscalibrated on this model.")
    p()
    cut = table.get("dual_cut")
    if cut:
        for m, t in table.items():
            if m in ("dual_cut", "logical_set"):
                continue
            if t["held_out"][0] == t["held_out"][0] and t["held_out"][0] >= cut["held_out"][0] - 0.05:
                FLAGS.append(f"[exp1 {cell}] '{NICE[m]}' passes held-out CFs at {fmt(t['held_out'][0])} vs cut "
                             f"{fmt(cut['held_out'][0])}: do NOT claim the cut beats this baseline on held-out data.")
            if t["truth"][0] == t["truth"][0] and t["truth"][0] >= cut["truth"][0] - 0.05:
                FLAGS.append(f"[exp1 {cell}] '{NICE[m]}' recovers the ground truth at {fmt(t['truth'][0])} vs cut "
                             f"{fmt(cut['truth'][0])}: do NOT claim the cut uniquely recovers it.")
        if cut["held_out"][0] == cut["held_out"][0] and cut["held_out"][0] < 0.8:
            FLAGS.append(f"[exp1 {cell}] the cut's held-out pass rate is {fmt(cut['held_out'][0])} (<0.8): frame as "
                         "'transfers in most cases', not 'transfers'.")
    return table


# ----------------------------------------------------------------------------- exp2

def summarize_exp2() -> None:
    data = cells("exp2")
    p("## Experiment 2: which positions form the cut at each depth")
    p()
    if not data:
        p("_missing: no exp2 outputs found_")
        p()
        return
    res = {}
    for cell, recs in data.items():
        if not recs:
            continue
        layers = recs[0]["layers"]
        n_layers = recs[0]["n_layers"]
        p(f"### {cell} ({len(recs)} cases, {n_layers} layers)")
        p()
        p("| depth | P1 cut found | P1 size | P1 = ground truth | P1 roles (share of cut positions) | "
          "P2 cut found | P2 size | P2 roles | mid-layer cut still passes here |")
        p("|---|---|---|---|---|---|---|---|---|")
        cres = {}
        for li in layers:
            es = [r["per_layer"][str(li)] for r in recs]
            f1 = [e for e in es if e["p1_found"]]
            roles1 = Counter(x for e in f1 for x in e["p1_roles"])
            tot1 = sum(roles1.values()) or 1
            r1s = ", ".join(f"{k} {v/tot1:.2f}" for k, v in roles1.most_common(3))
            has2 = "p2_found" in es[0]
            f2 = [e for e in es if e.get("p2_found")]
            roles2 = Counter(x for e in f2 for x in e.get("p2_roles", []))
            tot2 = sum(roles2.values()) or 1
            r2s = ", ".join(f"{k} {v/tot2:.2f}" for k, v in roles2.most_common(3))
            carry = [e["half_cut_passes_here"] for e in es if e.get("half_cut_passes_here") is not None]
            row = {"frac": es[0]["frac"], "p1_found": rc.wilson(len(f1), len(es)),
                   "p1_size": sum(len(e["p1_cut"]) for e in f1) / max(len(f1), 1),
                   "p1_truth": rc.wilson(sum(e["p1_equals_logical"] for e in f1), len(f1)),
                   "p1_roles": dict(roles1), "p2_found": rc.wilson(len(f2), len(es)) if has2 else None,
                   "p2_size": sum(len(e["p2_cut"]) for e in f2) / max(len(f2), 1) if has2 else None,
                   "p2_roles": dict(roles2), "carry": rc.wilson(sum(carry), len(carry))}
            cres[str(li)] = row
            p(f"| {row['frac']} | {fmt(row['p1_found'][0], 2)} | {fmt(row['p1_size'], 2)} | "
              f"{fmt(row['p1_truth'][0], 2)} | {r1s or '-'} | "
              f"{fmt(row['p2_found'][0], 2) if has2 else '-'} | {fmt(row['p2_size'], 2) if has2 else '-'} | "
              f"{r2s or '-'} | {fmt(row['carry'][0], 2)} |")
        p()
        p("Overlap of the P1 cut between consecutive depths (cases where both depths have a cut):")
        p()
        p("| depth pair | n | mean Jaccard | chance Jaccard (same sizes, same pool) | exact same set |")
        p("|---|---|---|---|---|")
        ov = {}
        for a, b in zip(layers[:-1], layers[1:]):
            js, ch, ex = [], [], 0
            for r in recs:
                ca, cb = r["per_layer"][str(a)]["p1_cut"], r["per_layer"][str(b)]["p1_cut"]
                if ca and cb:
                    js.append(rc.jaccard(ca, cb))
                    ch.append(rc.chance_jaccard(r["pool1_size"], len(ca), len(cb), n=1000))
                    ex += int(sorted(ca) == sorted(cb))
            if js:
                ov[f"{a}-{b}"] = {"n": len(js), "jaccard": sum(js) / len(js), "chance": sum(ch) / len(ch),
                                  "exact": ex / len(js)}
                fa, fb = recs[0]["per_layer"][str(a)]["frac"], recs[0]["per_layer"][str(b)]["frac"]
                p(f"| {fa} to {fb} | {len(js)} | {fmt(sum(js)/len(js))} | {fmt(sum(ch)/len(ch))} | {fmt(ex/len(js))} |")
        p()
        res[cell] = {"per_layer": cres, "overlap": ov}
    RESULTS["exp2"] = res


# ----------------------------------------------------------------------------- exp3

def summarize_exp3() -> None:
    p("## Experiment 3: examples")
    p()
    an = OUT / "exp3a_anatomy.json"
    if an.exists():
        a = json.loads(an.read_text(encoding="utf-8"))
        RESULTS["exp3a"] = a
        p("Controlled benchmark, submission's own case files: is the located cut exactly the task's ground-truth "
          "set (changed selector token + changed value token of the selected branch)?")
        p()
        p("| cell | cut found | cut == ground truth | cut contains ground truth |")
        p("|---|---|---|---|")
        for c, v in a.items():
            p(f"| {c} | {v['n_found']}/{v['n_valid']} | {v['cut_equals_ground_truth']} ({ci(v['rate_equals'])}) | "
              f"{v['cut_contains_ground_truth']} ({ci(v['rate_contains'])}) |")
        p()
        p("Rendered examples: `exp3a_examples.md` (markdown) and `exp3a_examples.tex` (LaTeX, for the appendix).")
        p()
    else:
        p("_missing: exp3a_anatomy.json_")
        p()
    for f in sorted(glob.glob(str(OUT / "exp3b_squad_*.jsonl"))):
        recs = rc.jsonl_read(Path(f))
        nf = [r for r in recs if not r["cut_found"]]
        ext = sum(1 for r in nf if r.get("ext_pool_found"))
        outside = sum(1 for r in nf if r.get("ext_pool_found") and r.get("ext_cut_outside_span"))
        sizes = [len(r["cut_tokens"]) for r in recs if r["cut_found"]]
        first = sum(1 for r in recs if r["cut_found"] and r["cut_index_in_span"] == [0])
        name = Path(f).stem
        RESULTS[name] = {"n": len(recs), "found": len(recs) - len(nf), "not_found": len(nf),
                         "not_found_but_ext_found": ext, "ext_uses_post_span": outside}
        p(f"**{name}**: valid {len(recs)}; cut found {len(recs)-len(nf)} (mean size "
          f"{fmt(sum(sizes)/max(len(sizes),1),2)}; cut is the span's first token alone in {first}); not found {len(nf)}, "
          f"of which {ext} become identifiable once the tokens right after the span are allowed "
          f"({outside} of those use a post-span position). Rendered: `{name}.md`.")
        p()


# ----------------------------------------------------------------------------- exp4

def summarize_exp4() -> None:
    data = cells("exp4")
    p("## Experiment 4: head level, causal importance rankings versus the head cut")
    p()
    if not data:
        p("_missing: no exp4 outputs found_")
        p()
        return
    res = {}
    p("| cell | n | head cut found | top-k DLA passes (paper) | top-k causal min passes | top-k causal ablate "
      "passes | top-k causal restore passes | random heads pass |")
    p("|---|---|---|---|---|---|---|---|")
    for cell, recs in data.items():
        f = [r for r in recs if r.get("head_cut_found")]
        row = {"n": len(recs), "found": rc.wilson(len(f), len(recs))}
        for m in ["dla", "causal_min", "causal_ablate", "causal_restore"]:
            row[m] = rc.wilson(sum(1 for r in f if r["topk"][m]["pass"]), len(f))
            row[m + "_overlap"] = sum(r["topk"][m]["overlap_with_cut"] for r in f) / max(len(f), 1)
        row["random"] = rc.bootstrap_mean([r["random_head_null"] for r in f if r.get("random_head_null") is not None])
        res[cell] = row
        p(f"| {cell} | {len(recs)} | {fmt(row['found'][0], 2)} | {fmt(row['dla'][0])} | {fmt(row['causal_min'][0])} "
          f"| {fmt(row['causal_ablate'][0])} | {fmt(row['causal_restore'][0])} | {fmt(row['random'][0])} |")
        for m in ["causal_min", "causal_ablate", "causal_restore"]:
            if row[m][0] == row[m][0] and row["found"][0] == row["found"][0] and row[m][0] >= 0.5:
                FLAGS.append(f"[exp4 {cell}] top-k heads by {m} pass the dual test at {row[m][0]:.2f}: the head-level "
                             "dissociation does NOT hold against this causal ranking; do not claim it does.")
    p()
    p("Mean overlap of each top-k set with the head cut: " + "; ".join(
        f"{c}: " + ", ".join(f"{m} {v[m + '_overlap']:.2f}" for m in ['dla', 'causal_min', 'causal_ablate', 'causal_restore'])
        for c, v in res.items()))
    p()
    RESULTS["exp4"] = res


def main() -> None:
    p("# Held-out tests, baselines, and layer overlap: results")
    p()
    p(f"outputs directory: `{OUT}`")
    p()
    summarize_exp1()
    summarize_exp2()
    summarize_exp3()
    summarize_exp4()
    p("## RISK FLAGS (read before quoting any number)")
    p()
    if FLAGS:
        for fl in FLAGS:
            p(f"- {fl}")
    else:
        p("- none raised")
    p()
    rc.ensure_out()
    (OUT / "R1_RESULTS.md").write_text("\n".join(LINES), encoding="utf-8")
    (OUT / "R1_RESULTS.json").write_text(json.dumps(RESULTS, indent=2, default=str), encoding="utf-8")
    print("\n".join(LINES))
    print(f"\n[summarize] wrote {OUT / 'R1_RESULTS.md'}")


if __name__ == "__main__":
    main()
