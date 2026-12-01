"""Summary -> $R2_OUT/R2_RESULTS.md (+ R2_RESULTS.json). CPU only.

  Exp 1: mean ablation at the cut vs the paper's scrub ablation, the same-answer mean
                 control, other same-size varying sets, and the complement.
  Exp 2: per-region clean/corrupted differences, cut-found, and the changed-position nulls.
Ends with RISK FLAGS: read them before quoting any number.
"""
from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from typing import Any, Dict, List

import r2_common as r2
from r2_common import rc

LINES: List[str] = []
FLAGS: List[str] = []


def p(s: str = "") -> None:
    LINES.append(s)


def rate(xs: List[bool]) -> str:
    n = len(xs)
    if n == 0:
        return "-"
    k = sum(1 for x in xs if x)
    r, lo, hi = rc.wilson(k, n)
    return f"{r:.3f} [{lo:.3f}, {hi:.3f}] ({k}/{n})"


def mean_ci(xs: List[float]) -> str:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return "-"
    m, lo, hi = rc.bootstrap_mean(xs)
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def fnum(x) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


# ----------------------------------------------------------------------------- exp 1

def exp1_cell(name: str, recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [r for r in recs if r.get("status") == "ok"]
    bad = len(recs) - len(ok)
    p(f"### {name}")
    p()
    p(f"cases with a cut: {len(recs)}; analysed: {len(ok)} (skipped {bad}); "
      f"cut still passes the paper's dual test on recompute: {rate([r['cut_still_passes_dual'] for r in ok])}")
    if ok:
        p(f"fillings used per mean: neutral {statistics.mean(r['n_fillings_neutral'] for r in ok):.1f}, "
          f"same-answer {statistics.mean(r['n_fillings_same'] for r in ok):.1f}; clean-answer share in the "
          f"neutral mean {statistics.mean(r['neutral_clean_answer_share'] for r in ok):.3f} (exact balance = 1/6 = 0.167)")
        p(f"mean shift of the patched state at the cut (L2): scrub {statistics.mean(r['cut_scrub_shift_norm'] for r in ok):.1f}, "
          f"neutral mean {statistics.mean(r['cut_mean_shift_norm_neutral'] for r in ok):.1f}, "
          f"same-answer mean {statistics.mean(r['cut_mean_shift_norm_same'] for r in ok):.1f}")
    p()
    p("| patch in the clean run | answer flips (argmax != clean) | removal pass (flip and drop >= 0.8) | "
      "normalized drop of p(clean) | p(clean) after | argmax = corrupted run's answer |")
    p("|---|---|---|---|---|---|")
    res: Dict[str, Any] = {"n": len(ok)}

    def row(label, evs):
        evs = [e for e in evs if e]
        p(f"| {label} | {rate([e['flipped'] for e in evs])} | {rate([e['removal_pass'] for e in evs])} | "
          f"{mean_ci([e['drop'] for e in evs])} | {mean_ci([e['p_correct'] for e in evs])} | "
          f"{rate([e['argmax_is_scrub_answer'] for e in evs])} |")
        n = len(evs)
        return {"n": n, "flip": sum(e["flipped"] for e in evs) / n if n else None,
                "removal": sum(e["removal_pass"] for e in evs) / n if n else None,
                "drop": statistics.mean(e["drop"] for e in evs) if n else None}

    res["scrub"] = row("cut, corrupted state (paper's ablation)", [r["scrub"] for r in ok])
    res["mean_neutral"] = row("**cut, neutral mean (no competing answer)**", [r["mean_neutral"] for r in ok])
    res["mean_same"] = row("cut, same-answer mean (control)", [r["mean_same_answer"] for r in ok])
    # other sets: per-case rate, then case-level mean (each case weighs equally)
    per_case = [sum(o["flipped"] for o in r["other_sets"]) / len(r["other_sets"]) for r in ok if r["other_sets"]]
    per_case_rm = [sum(o["removal_pass"] for o in r["other_sets"]) / len(r["other_sets"]) for r in ok if r["other_sets"]]
    per_case_drop = [statistics.mean(o["drop"] for o in r["other_sets"]) for r in ok if r["other_sets"]]
    p(f"| other same-size varying sets, neutral mean (per-case mean over sets) | {mean_ci(per_case)} | "
      f"{mean_ci(per_case_rm)} | {mean_ci(per_case_drop)} | - | - |")
    res["other_sets"] = {"n_cases": len(per_case), "flip": statistics.mean(per_case) if per_case else None,
                         "removal": statistics.mean(per_case_rm) if per_case_rm else None,
                         "drop": statistics.mean(per_case_drop) if per_case_drop else None,
                         "mean_n_sets": statistics.mean(len(r["other_sets"]) for r in ok if r["other_sets"]) if per_case else None}
    res["complement"] = row("complement (all other varying pool positions), neutral mean",
                            [r["complement"] for r in ok])
    p()
    if per_case:
        p(f"other varying sets per case: {res['other_sets']['mean_n_sets']:.1f} on average; "
          f"cases where ANY other same-size varying set also achieves removal: "
          f"{rate([any(o['removal_pass'] for o in r['other_sets']) for r in ok if r['other_sets']])}")
        p()
    # flags
    mn, ms = res["mean_neutral"], res["mean_same"]
    if mn["n"] and mn["removal"] is not None and mn["removal"] < 0.8:
        FLAGS.append(f"[exp1 {name}] neutral-mean removal at the cut is {mn['removal']:.2f} (<0.8): the override "
                     "reading is NOT ruled out in all cases; quote the rate, do not say 'in every case'.")
    if mn["n"] and mn["flip"] is not None and mn["flip"] < 0.5:
        FLAGS.append(f"[exp1 {name}] neutral mean flips only {mn['flip']:.2f}: do NOT use this cell as evidence "
                     "against the override reading.")
    if ms["n"] and ms["flip"] is not None and ms["flip"] > 0.2:
        FLAGS.append(f"[exp1 {name}] the same-answer mean flips the answer in {ms['flip']:.2f} of cases: averaging "
                     "itself is disruptive here, so the neutral-mean result is not cleanly interpretable.")
    oth = res["other_sets"]
    if oth["removal"] is not None and mn["removal"] and oth["removal"] >= 0.5 * mn["removal"]:
        FLAGS.append(f"[exp1 {name}] other varying sets reach removal {oth['removal']:.2f} vs the cut "
                     f"{mn['removal']:.2f}: the cut is not distinctive under mean ablation here.")
    cp = res["complement"]
    if cp["n"] and cp["flip"] is not None and cp["flip"] > 0.2:
        FLAGS.append(f"[exp1 {name}] mean-ablating the complement flips {cp['flip']:.2f}: information outside the "
                     "cut also matters under this patch; read carefully.")
    return res


def exp1() -> Dict[str, Any]:
    p("## Experiment 1: required pathway or override? Mean ablation at the cut")
    p()
    p("Cuts: held-out run at the paper's layer. Neutral mean = average layer-L state at the cut over fillings "
      "balanced over both selector states and all six answers (clean answer included at 1/6). "
      "Override predicts the clean answer survives; a required pathway predicts it collapses. "
      "Chance p(clean) over six labels = 0.167.")
    p()
    files = sorted(r2.R2_OUT.glob("r2exp1_*.jsonl"))
    if not files:
        p("_missing: no r2exp1_*.jsonl_")
        p()
        return {}
    out, pooled = {}, []
    for f in files:
        recs = rc.jsonl_read(f)
        pooled += recs
        out[f.stem] = exp1_cell(f.stem, recs)
    if len(files) > 1:
        out["POOLED"] = exp1_cell("POOLED", pooled)
    return out


# ----------------------------------------------------------------------------- exp 2

NULLS = [("changed_enlarged", "span + changed post-span context (corrected enlarged null)"),
         ("changed_post", "changed post-span context only"),
         ("changed_near", "changed, nearest positions after the span (hardest)"),
         ("old_control", "paper's control-only null (pre-span, unchanged), reproduced")]
REGIONS = ["instruction", "pre_span_context", "span", "post_span_context", "question_and_prompt", "final_position"]


def exp2_cell(name: str, recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    v = [r for r in recs if r.get("valid")]
    fd = [r for r in v if r.get("cut_found")]
    p(f"### {name}")
    p()
    p(f"valid {len(v)}; cut found {rate([r['cut_found'] for r in v])}; mean cut size "
      f"{fnum(statistics.mean(r['cut_size'] for r in fd)) if fd else '-'}")
    p()
    p("Clean vs corrupted layer-L difference by region (L2 norm per position; mean over cases):")
    p()
    p("| region | mean positions | mean diff | max diff (max over cases) | share of positions changed (> 1e-3) |")
    p("|---|---|---|---|---|")
    res: Dict[str, Any] = {"n_valid": len(v), "cut_found": len(fd) / len(v) if v else None, "regions": {}}
    for g in REGIONS:
        st = [r["diff_by_region"][g] for r in v if r["diff_by_region"][g].get("n")]
        if not st:
            p(f"| {g} | 0 | - | - | - |")
            continue
        mx = max(s["max"] for s in st)
        res["regions"][g] = {"mean": statistics.mean(s["mean"] for s in st), "max": mx,
                             "frac_changed": statistics.mean(s["frac_changed"] for s in st)}
        p(f"| {g} | {statistics.mean(s['n'] for s in st):.1f} | {res['regions'][g]['mean']:.3g} | {mx:.3g} | "
          f"{res['regions'][g]['frac_changed']:.3f} |")
    p()
    if res["regions"].get("pre_span_context", {}).get("max", 0) > 1e-2:
        FLAGS.append(f"[exp2 {name}] some pre-span positions DO change (max diff "
                     f"{res['regions']['pre_span_context']['max']:.3g}); check the tokenization before saying they are identical.")
    p("Size-matched nulls (cases with a cut; per-case pass rate averaged over cases):")
    p()
    p("| null | cases | mean pool size | mean diff in pool | pass rate | cases with any pass | mean restore | mean ablate |")
    p("|---|---|---|---|---|---|---|---|")
    res["nulls"] = {}
    for key, label in NULLS:
        ns = [r["nulls"][key] for r in fd if r.get("nulls", {}).get(key, {}).get("rate") is not None]
        if not ns:
            p(f"| {label} | 0 | - | - | - | - | - | - |")
            continue
        rates = [n["rate"] for n in ns]
        res["nulls"][key] = {"n": len(ns), "rate": statistics.mean(rates),
                             "any": sum(1 for x in rates if x > 0) / len(rates),
                             "mean_restore": statistics.mean(n["mean_restore"] for n in ns),
                             "mean_ablate": statistics.mean(n["mean_ablate"] for n in ns)}
        pdiff = [n["pool_mean_diff"] for n in ns if n.get("pool_mean_diff") is not None]
        p(f"| {label} | {len(ns)} | {statistics.mean(n['pool_size'] for n in ns):.1f} | "
          f"{statistics.mean(pdiff) if pdiff else float('nan'):.3g} | {mean_ci(rates)} | "
          f"{rate([x > 0 for x in rates])} | {res['nulls'][key]['mean_restore']:.3f} | "
          f"{res['nulls'][key]['mean_ablate']:.3f} |")
    p()
    cf = res["cut_found"] or 0
    for key, _ in NULLS[:3]:
        n = res["nulls"].get(key)
        if n and n["rate"] >= 0.10:
            FLAGS.append(f"[exp2 {name}] {key} null passes at {n['rate']:.3f} (>= 0.10): do not call it near zero.")
        if n and cf and n["rate"] >= 0.25 * cf:
            FLAGS.append(f"[exp2 {name}] {key} null {n['rate']:.3f} is >= 1/4 of cut-found {cf:.2f}: weak separation.")
    old = res["nulls"].get("old_control")
    if old and (abs(old["mean_restore"]) > 0.01 or abs(old["mean_ablate"]) > 0.01):
        FLAGS.append(f"[exp2 {name}] the reproduced old control is not a pure no-op (restore {old['mean_restore']:.3f}, "
                     f"ablate {old['mean_ablate']:.3f}); do not claim it is exactly zero.")
    return res


def exp2() -> Dict[str, Any]:
    p("## Experiment 2: real-data controls from positions the corruption changes")
    p()
    files = sorted(r2.R2_OUT.glob("r2exp2_*.jsonl"))
    if not files:
        p("_missing: no r2exp2_*.jsonl_")
        p()
        return {}
    cells: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for f in files:
        cell = f.stem.rsplit("_shard", 1)[0]
        cells[cell] += rc.jsonl_read(f)
    out = {cell: exp2_cell(cell, recs) for cell, recs in sorted(cells.items())}
    # compact table
    p("### Compact table")
    p()
    p("| cell | n | cut found | null: span + changed context | null: changed context | null: nearest changed | old control-only |")
    p("|---|---|---|---|---|---|---|")
    for cell, r in out.items():
        g = lambda k: fnum(r["nulls"].get(k, {}).get("rate")) if r.get("nulls") else "-"  # noqa: E731
        p(f"| {cell} | {r['n_valid']} | {fnum(r['cut_found'])} | {g('changed_enlarged')} | {g('changed_post')} | "
          f"{g('changed_near')} | {g('old_control')} |")
    p()
    return out


def main() -> None:
    p("# Mean ablation and changed-position nulls: results")
    p()
    res = {"exp1": exp1(), "exp2": exp2()}
    p("## RISK FLAGS (read before quoting any number)")
    p()
    for fl in FLAGS or ["none raised"]:
        p(f"- {fl}")
    p()
    r2.ensure_out()
    (r2.R2_OUT / "R2_RESULTS.md").write_text("\n".join(LINES), encoding="utf-8")
    (r2.R2_OUT / "R2_RESULTS.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print("\n".join(LINES))
    print(f"\n[r2] wrote {r2.R2_OUT / 'R2_RESULTS.md'}")


if __name__ == "__main__":
    main()
