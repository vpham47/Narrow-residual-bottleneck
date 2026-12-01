"""R1 Experiment 3b, GPU: real-text (SQuAD) examples where a dual cut is and is not
identified, with the reason.

Re-runs the submission's SQuAD procedure (ext4b/ext4c: same items via the same seeded builder,
same prompt, same layer, same span-restricted greedy dual search, same patching) and logs the
TEXT: question, gold answer, distractor, the passage window, the located positions as tokens, and
the greedy trajectory (best min(restore, ablate) reached at each step).

For cases where no cut exists inside the answer span, a diagnostic re-search over the span plus
the next --ext-after tokens tests one concrete explanation: by the tested layer the information
has already been copied past the span, so no subset of the span alone can carry it.

Output: $R1_OUT/exp3b_squad_<model>.jsonl and $R1_OUT/exp3b_squad_<model>.md
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from typing import Any, Dict, List

import r1_common as rc

rc.use_main_experiment()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import custom_experiment as ce  # noqa: E402
import ext4b_freeform_qa as e4  # noqa: E402

PRE = "Read the passage and answer the question with the exact answer span.\n\nPassage: "


def greedy(model, L, ec, es, ch, sh, cand, tgt, cp, sp, harm, max_cut):
    chosen, remaining, traj = [], list(cand), []
    while remaining and len(chosen) < max_cut:
        best, bm, bs = None, -math.inf, None
        for pp in remaining:
            rs, as_, ra, aa = e4.sc(model, L, ec, es, ch, sh, chosen + [pp], tgt, cp, sp, harm)
            m = min(rs if pd.notna(rs) else -9, as_ if pd.notna(as_) else -9)
            if m > bm:
                bm, best, bs = m, pp, (rs, as_, ra, aa)
        chosen.append(best)
        remaining.remove(best)
        traj.append({"added": int(best), "restore": bs[0], "ablate": bs[1], "min": bm})
        if e4.qual(*bs, tgt):
            return list(chosen), traj
    return [], traj


def window(ctx: str, start: int, gold: str, w: int = 160) -> str:
    a, b = max(0, start - w), min(len(ctx), start + len(gold) + w)
    return ("..." if a > 0 else "") + ctx[a:start] + "[[" + gold + "]]" + ctx[start + len(gold):b] + ("..." if b < len(ctx) else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-items", type=int, default=500)
    ap.add_argument("--max-valid", type=int, default=40)
    ap.add_argument("--max-cut", type=int, default=4)
    ap.add_argument("--ext-after", type=int, default=8)
    ap.add_argument("--layer-label", default="half")
    ap.add_argument("--tag", default="exp3b_squad")
    args = ap.parse_args()
    out = rc.ensure_out()
    model_id = args.model_id or str(ce.MODEL_SPECS[args.model_key]["model_id"])
    print(f"[exp3b] loading {model_id}", flush=True)
    model, tok = ce.load_model_and_tokenizer(model_id)
    L = ce.resolve_layer_index(len(ce.resolve_decoder_layers(model)), args.layer_label)
    dev = ce.model_input_device(model)
    path = out / f"{args.tag}_{args.model_key}.jsonl"
    if path.exists():
        path.unlink()
    recs: List[Dict[str, Any]] = []
    try:
        items = e4.build_items(tok, args.n_items, args.shard)
        nv = 0
        for idx, it in enumerate(items):
            if nv >= args.max_valid:
                break
            post = f"\n\nQuestion: {it['q']}\nAnswer:"
            ec = e4.encode(tok, dev, PRE, it["ctx"], post, it["start"], it["gold"])
            es = e4.encode(tok, dev, PRE, it["corrupt"], post, it["start"], it["distr"])
            if ec is None or es is None or ec.prompt_len != es.prompt_len or ec.evidence_positions != es.evidence_positions:
                continue
            tgt = it["gold_ft"]
            cp, c_arg, ch = e4.target_prob(model, ec, tgt, L, True)
            sp, s_arg, sh = e4.target_prob(model, es, tgt, L, True)
            harm = cp - sp
            if not (c_arg == tgt and harm >= e4.HARM):
                continue
            nv += 1
            span = list(ec.evidence_positions)
            cut, traj = greedy(model, L, ec, es, ch, sh, span, tgt, cp, sp, harm, args.max_cut)
            dec = lambda ps: [tok.decode([int(ec.input_ids[0, p])]) for p in ps]  # noqa: E731
            rec: Dict[str, Any] = {
                "item_index": idx, "shard": args.shard, "question": it["q"], "gold": it["gold"],
                "distractor": it["distr"], "passage_window": window(it["ctx"], it["start"], it["gold"]),
                "span_tokens": dec(span), "cut_found": bool(cut), "cut_tokens": dec(cut),
                "cut_index_in_span": [span.index(p) for p in cut], "trajectory": traj, "harm": harm,
                "clean_p": cp, "cf_p": sp,
            }
            if not cut:
                after = [p for p in range(max(span) + 1, min(ec.prompt_len, max(span) + 1 + args.ext_after))]
                diff = np.linalg.norm(ch - sh, axis=1)
                ext = sorted(set(span) | set(after))
                cut2, traj2 = greedy(model, L, ec, es, ch, sh, ext, tgt, cp, sp, harm, args.max_cut)
                rec.update({"ext_pool_found": bool(cut2), "ext_cut_tokens": dec(cut2),
                            "ext_cut_outside_span": [int(p) for p in cut2 if p not in span],
                            "ext_trajectory": traj2,
                            "resid_diff_after_span": [float(diff[p]) for p in after]})
            rc.jsonl_append(path, rec)
            recs.append(rec)
            print(f"  [{nv:3d}] found={rec['cut_found']} cut={rec['cut_tokens']} gold={it['gold']!r}"
                  + ("" if cut else f" | ext_found={rec.get('ext_pool_found')} {rec.get('ext_cut_tokens')}"), flush=True)
    finally:
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    nf = [r for r in recs if not r["cut_found"]]
    md = [f"# Real-text examples: SQuAD, {args.model_key}", "",
          f"valid {len(recs)}; cut found {sum(r['cut_found'] for r in recs)}; "
          f"not found {len(nf)}; of those, found once the {args.ext_after} tokens after the span are allowed: "
          f"{sum(1 for r in nf if r.get('ext_pool_found'))}", ""]
    shown_f = [r for r in recs if r["cut_found"]][:4]
    for r in shown_f + nf[:4]:
        md += [f"## {'IDENTIFIED' if r['cut_found'] else 'NOT IDENTIFIED'}: {r['question']}", "",
               f"gold `{r['gold']}` vs distractor `{r['distractor']}`", "", "> " + r["passage_window"].replace("\n", " "), "",
               f"answer-span tokens: {r['span_tokens']}; located cut: {r['cut_tokens'] or 'none'}", "",
               "greedy trajectory (min(restore, ablate) after each added position): "
               + ", ".join(f"{t['min']:.2f}" for t in r["trajectory"]), ""]
        if not r["cut_found"]:
            md += [f"extended pool (span + next {args.ext_after} tokens): found={r.get('ext_pool_found')}, "
                   f"cut tokens {r.get('ext_cut_tokens')}", ""]
    (out / f"{args.tag}_{args.model_key}.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[exp3b] wrote {path} and .md", flush=True)


if __name__ == "__main__":
    main()
