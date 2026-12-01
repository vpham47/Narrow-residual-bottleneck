"""R1 Experiment 3a, CPU only: rendered controlled-benchmark examples where a dual cut is
identified (typical narrow cut), identified but wide, and not identified; plus the per-cell
"anatomy" table: how often the located cut is exactly the task's ground-truth set (changed
selector token + changed value token of the selected branch).

Reads the SUBMISSION's own case files (experiment/custom_outputs/<tag>_<model>_<pack>_cases.csv)
and prompts.jsonl; needs only the model's tokenizer (no GPU, no weights).

Outputs: $R1_OUT/exp3a_anatomy.json, $R1_OUT/exp3a_examples.md, $R1_OUT/exp3a_examples.tex
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from typing import Any, Dict, List

import r1_common as rc

rc.use_main_experiment()

import pandas as pd  # noqa: E402
import torch  # noqa: E402

import custom_experiment as ce  # noqa: E402

DEFAULT_CELLS = [
    "phase2:qwen_instruct_7b:pack_a", "phase2:qwen_instruct_7b:pack_b",
    "phase3:qwen_instruct_14b:pack_a", "phase3:qwen_instruct_14b:pack_b",
    "phase3:gemma2_it_9b:pack_a",
]


def tex_escape(s: str) -> str:
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(rep.get(c, c) for c in s)


def render(tok, row, cut: List[int], logical: List[int], enc_c, enc_s) -> Dict[str, str]:
    """Render the task block (evidence lines + question). Cut tokens are [[bracketed]]; tokens
    changed by the counterfactual are marked with *stars*; LaTeX uses colour boxes."""
    spans = rc.segment_spans(tok, ce.render_segments(row, scrubbed=False))
    first = min(s for g, s, e in spans if g in ce.GROUP_ORDER)
    last = max(e for g, s, e in spans if g == "question")
    cutset = set(cut)
    md_c, md_s, tx_c = [], [], []
    for p in range(first, last):
        tc = tok.decode([int(enc_c.input_ids[0, p])])
        ts = tok.decode([int(enc_s.input_ids[0, p])])
        changed = tc != ts
        mc = mark(tc, "*", "*") if changed else tc
        ms = mark(ts, "*", "*") if changed else ts
        if p in cutset:
            mc, ms = mark(mc, "[[", "]]"), mark(ms, "[[", "]]")
        md_c.append(mc)
        md_s.append(ms)
        if p in cutset:
            t = mark(tc, r"\colorbox{cutblue}{", "}", esc=True)
        elif changed:
            t = mark(tc, r"\underline{", "}", esc=True)
        else:
            t = tex_escape(tc)
        tx_c.append(t.replace("\n", r"\\" + "\n"))
    return {"clean_md": "".join(md_c), "cf_md": "".join(md_s), "clean_tex": "".join(tx_c)}


def mark(t: str, left: str, right: str, esc: bool = False) -> str:
    """Wrap the non-whitespace core of a token, keeping its leading/trailing whitespace."""
    core = t.strip()
    if not core:
        return tex_escape(t) if esc else t
    lead = t[: len(t) - len(t.lstrip())]
    trail = t[len(t.rstrip()):]
    return lead + left + (tex_escape(core) if esc else core) + right + trail


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=DEFAULT_CELLS, help="tag:model_key:pack")
    ap.add_argument("--tokenizer-override", nargs="*", default=[],
                    help="model_key=hf_id, e.g. qwen_instruct_7b=Qwen/Qwen2.5-0.5B-Instruct (same vocab)")
    args = ap.parse_args()
    overrides = dict(s.split("=", 1) for s in args.tokenizer_override)
    out = rc.ensure_out()
    rows = {r["prompt_id"]: r for r in ce.jsonl_load(rc.EXP_DIR / "prompts.jsonl")}
    toks: Dict[str, Any] = {}
    anatomy: Dict[str, Any] = {}
    examples: List[Dict[str, Any]] = []
    for cell in args.cells:
        tag, mk, pack = cell.split(":")
        f = rc.EXP_DIR / "custom_outputs" / f"{tag}_{mk}_{pack}_cases.csv"
        if not f.exists():
            print(f"[exp3a] skip missing {f}")
            continue
        if mk not in toks:
            from transformers import AutoTokenizer
            toks[mk] = AutoTokenizer.from_pretrained(overrides.get(mk, str(ce.MODEL_SPECS[mk]["model_id"])),
                                                     trust_remote_code=True)
        tok = toks[mk]
        d = pd.read_csv(f)
        d = d[d["valid_case"] == True]  # noqa: E712
        n_found = n_exact = n_contains = 0
        roles_ctr: Counter = Counter()
        cases = []
        for _, r in d.iterrows():
            row = rows.get(str(r["prompt_id"]))
            if row is None or row["prompt_family"] not in rc.SELECTOR_FAMILIES:
                continue
            ec = ce.encode_prompt(tok, torch.device("cpu"), ce.render_segments(row, scrubbed=False))
            es = ce.encode_prompt(tok, torch.device("cpu"), ce.render_segments(row, scrubbed=True))
            if ec.prompt_len != es.prompt_len:
                continue
            logical = rc.logical_set(row, ec, es)
            cut = sorted(json.loads(str(r["min_cut_positions_json"]))) if bool(r["cut_found"]) else []
            roles = rc.position_roles(row, tok, ec, es)
            if cut:
                n_found += 1
                n_exact += int(cut == logical)
                n_contains += int(set(logical) <= set(cut))
                for p in cut:
                    roles_ctr[roles.get(p, "?")] += 1
            cases.append((r, row, cut, logical, ec, es))
        nv = len(cases)
        anatomy[cell] = {
            "n_valid": nv, "n_found": n_found,
            "cut_equals_ground_truth": n_exact, "cut_contains_ground_truth": n_contains,
            "rate_equals": rc.wilson(n_exact, n_found), "rate_contains": rc.wilson(n_contains, n_found),
            "cut_position_roles": dict(roles_ctr),
        }
        print(f"[exp3a] {cell}: found {n_found}/{nv}; cut == ground truth {n_exact}; contains {n_contains}", flush=True)
        # pick examples: typical (==logical, size 2, one per family), widest, not found
        picked = []
        for fam in rc.SELECTOR_FAMILIES:
            for c in cases:
                if c[1]["prompt_family"] == fam and c[2] and c[2] == c[3] and len(c[2]) == 2:
                    picked.append(("identified, narrow (= ground truth)", c))
                    break
        wide = [c for c in cases if c[2] and len(c[2]) >= 5]
        if wide:
            picked.append(("identified, wide", max(wide, key=lambda c: len(c[2]))))
        nf = [c for c in cases if not c[2]]
        if nf:
            picked.append(("not identified (no qualifying set)", nf[0]))
        for kind, (r, row, cut, logical, ec, es) in picked:
            rr = render(tok, row, cut, logical, ec, es)
            examples.append({
                "cell": cell, "kind": kind, "prompt_id": row["prompt_id"], "family": row["prompt_family"],
                "answer_clean": row["correct_label"], "answer_cf": ce.compute_target_label(rc.scrubbed_view(row)),
                "cut_size": len(cut), "cut_equals_ground_truth": cut == logical,
                "restore": None if pd.isna(r.get("restore_score", float("nan"))) else float(r["restore_score"]),
                "ablate": None if pd.isna(r.get("ablate_score", float("nan"))) else float(r["ablate_score"]),
                "harm": float(r["harm"]), **rr,
            })
    (out / "exp3a_anatomy.json").write_text(json.dumps(anatomy, indent=2), encoding="utf-8")
    md = ["# Examples (controlled benchmark)", "",
          "`[[x]]` = position in the located cut; `*x*` = token changed by the counterfactual.", ""]
    tex = [r"% requires \usepackage{xcolor}; \definecolor{cutblue}{RGB}{198,219,239}", ""]
    for e in examples:
        md += [f"## {e['kind']}  ({e['cell']}, {e['prompt_id']})", "",
               f"answer {e['answer_clean']} (clean) vs {e['answer_cf']} (counterfactual); cut size {e['cut_size']}; "
               f"equals ground truth: {e['cut_equals_ground_truth']}; restore {e['restore']}, ablate {e['ablate']}", "",
               "Clean:", "```", e["clean_md"].rstrip(), "```", "Counterfactual:", "```", e["cf_md"].rstrip(), "```", ""]
        tex += [r"\paragraph{" + tex_escape(e["kind"]) + "}" + f" ({tex_escape(e['cell'])}, cut size {e['cut_size']})",
                r"{\small\ttfamily", e["clean_tex"].rstrip(), r"}", ""]
    (out / "exp3a_examples.md").write_text("\n".join(md), encoding="utf-8")
    (out / "exp3a_examples.tex").write_text("\n".join(tex), encoding="utf-8")
    print(f"[exp3a] wrote {out/'exp3a_anatomy.json'}, exp3a_examples.md, exp3a_examples.tex")


if __name__ == "__main__":
    main()
