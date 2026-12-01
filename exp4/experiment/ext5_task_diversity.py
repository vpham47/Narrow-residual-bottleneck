"""This project — Extension 5: task-diversity min-cut on real data types.

Tests whether the minimal-causal-cut law (narrow, null-beating evidence->answer neck)
replicates beyond synthetic routing + single-hop SQuAD, on:
  - hotpot : HotpotQA distractor (MULTI-HOP QA; 10-paragraph context incl. distractors)
  - gsm8k  : GSM8K (MATH; corrupt a number in the problem)

Shared paradigm (same scientific object as ext4c):
  clean prompt vs token-aligned corrupted prompt, known evidence span, single-token target,
  greedy dual sufficient-and-necessary cut over the span, permutation null over an ENLARGED
  pool = span tokens + pre-span uncontaminated control tokens (verified diff<=1e-3 at L; pre-
  span because causal attention only contaminates positions AFTER the corruption).

Builder per task returns items: {pre, ctx, corrupt_ctx, post, span_char_start, span_text,
distr_text, target_first_tok_id}. The cut/null engine is task-agnostic (reused below).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

import custom_experiment as ce
import ext4b_freeform_qa as e4   # reuse encode / target_prob / patch / sc / qual

THR = 0.8
HARM = 0.20


# ----------------------------- task builders -----------------------------

def first_tok(tok, text):
    for cand in [" " + text, text]:
        ids = tok.encode(cand, add_special_tokens=False)
        if ids:
            return int(ids[0])
    return None


def build_hotpot(tok, n_target, shard):
    """Multi-hop QA. Context = concatenated 10 paragraphs (incl. distractors). Corrupt the
    gold answer span in its supporting paragraph with a token-length-matched distractor."""
    from datasets import load_dataset
    d = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    rng = random.Random(9100 + shard)
    idxs = list(range(len(d)))
    rng.shuffle(idxs)
    half = len(idxs) // 2
    idxs = idxs[:half] if shard == 0 else idxs[half:]
    # distractor pool: short answers
    pool = []
    for i in idxs[:3000]:
        a = d[i]["answer"]
        if a not in ("yes", "no") and 1 <= len(tok.encode(a, add_special_tokens=False)) <= 5:
            pool.append(a)
    items = []
    for i in idxs:
        if len(items) >= n_target:
            break
        ex = d[i]
        ans = ex["answer"]
        if ans in ("yes", "no") or len(ans) > 30:
            continue
        atok = tok.encode(ans, add_special_tokens=False)
        if not (1 <= len(atok) <= 5):
            continue
        # build context string from the 10 paragraphs; find the answer span
        titles = ex["context"]["title"]
        sents = ex["context"]["sentences"]
        ctx_parts = []
        for t, ss in zip(titles, sents):
            ctx_parts.append("".join(ss))
        ctx = " ".join(ctx_parts)
        pos = ctx.find(ans)
        if pos < 0:
            continue
        cand = [x for x in pool if len(tok.encode(x, add_special_tokens=False)) == len(atok)
                and x.lower() != ans.lower() and x.lower() not in ctx.lower()
                and first_tok(tok, x) != first_tok(tok, ans)]
        if not cand:
            continue
        distr = rng.choice(cand)
        corrupt = ctx[:pos] + distr + ctx[pos + len(ans):]
        items.append({"pre": "Read the passages and answer the question with the exact answer span.\n\nPassages: ",
                      "ctx": ctx, "corrupt": corrupt,
                      "post": f"\n\nQuestion: {ex['question']}\nAnswer:",
                      "start": pos, "span_text": ans, "distr_text": distr,
                      "tgt": first_tok(tok, ans)})
    return items


def build_gsm8k(tok, n_target, shard):
    """Math. Corrupt the FIRST integer in the question with a different integer of the same
    digit/token length; target = first token of the model's clean numeric answer (we just use
    the gold final number's first token). The evidence span is that integer."""
    from datasets import load_dataset
    d = load_dataset("openai/gsm8k", "main", split="test")
    rng = random.Random(9200 + shard)
    idxs = list(range(len(d)))
    rng.shuffle(idxs)
    half = len(idxs) // 2
    idxs = idxs[:half] if shard == 0 else idxs[half:]
    items = []
    for i in idxs:
        if len(items) >= n_target:
            break
        ex = d[i]
        q = ex["question"]
        # gold final answer after '####'
        m = re.search(r"####\s*([\-0-9,\.]+)", ex["answer"])
        if not m:
            continue
        gold = m.group(1).replace(",", "").strip()
        # find first standalone integer in the question
        mm = re.search(r"\b(\d{1,4})\b", q)
        if not mm:
            continue
        num = mm.group(1); start = mm.start(1)
        ntok = tok.encode(num, add_special_tokens=False)
        # distractor: same token length, different value
        cands = [str(v) for v in range(int(num) + 1, int(num) + 60)
                 if len(tok.encode(str(v), add_special_tokens=False)) == len(ntok) and str(v) != num]
        if not cands:
            continue
        distr = rng.choice(cands)
        corrupt = q[:start] + distr + q[start + len(num):]
        # Target = first DIGIT token of the gold answer. Put the leading space INTO the prompt
        # (post ends with a space) so the digit is the immediate next token, not a space.
        gt = first_tok(tok, gold)            # token id for " <gold>" — but we want the digit
        digit_tok = tok.encode(gold, add_special_tokens=False)
        if not digit_tok:
            continue
        gt = int(digit_tok[0])               # first token of gold WITHOUT leading space
        items.append({"pre": "Solve the problem. Give only the final numeric answer.\n\nProblem: ",
                      "ctx": q, "corrupt": corrupt,
                      "post": "\n\nThe final answer is: ",   # trailing space -> digit is next token
                      "start": start, "span_text": num, "distr_text": distr, "tgt": gt})
    return items


def build_nq(tok, n_target, shard):
    """LONG-CONTEXT single-hop QA (Natural Questions). Real Wikipedia documents (3k-12k NQ
    tokens). We strip HTML tokens, window a LONG passage ending just after the gold short-answer
    span, and corrupt that span with a length-matched distractor. This is the large-candidate-
    pool stress test: the null pool (span + uncontaminated pre-span control positions) is far
    larger than hotpot/gsm8k (~hundreds vs ~10-19), the hardest power test for the min-cut."""
    from datasets import load_dataset
    ds = load_dataset("natural_questions", "default", split="validation", streaming=True)
    rng = random.Random(9300 + shard)
    items, pool, seen = [], [], 0
    WINDOW_CHARS = 4000          # ~800-1100 model tokens of context before+around the answer
    for ex in ds:
        if len(items) >= n_target:
            break
        sa = ex["annotations"]["short_answers"]
        grp = next((g for g in sa if g and g.get("text") and g.get("start_token")), None)
        if grp is None:
            continue
        seen += 1
        # shard by parity of running index (streaming -> no global shuffle)
        if seen % 2 != shard:
            continue
        doc = ex["document"]["tokens"]
        toks, is_html = doc["token"], doc["is_html"]
        ans = grp["text"][0]
        atok = tok.encode(ans, add_special_tokens=False)
        if not (1 <= len(atok) <= 5) or len(ans) > 40:
            continue
        st, en = grp["start_token"][0], grp["end_token"][0]
        if any(is_html[st:en]):
            continue
        # rebuild readable text from non-html tokens, tracking the answer span char offset
        parts, span_char_start = [], None
        cur = 0
        for j, (t, h) in enumerate(zip(toks, is_html)):
            if h:
                continue
            if j == st:
                span_char_start = cur
            parts.append(t)
            cur += len(t) + 1     # +1 for the joining space
        if span_char_start is None:
            continue
        full = " ".join(parts)
        # exact answer string as it appears in the rebuilt text
        ans_in_text = " ".join(toks[k] for k in range(st, en) if not is_html[k])
        if full[span_char_start:span_char_start + len(ans_in_text)] != ans_in_text:
            continue
        # window: keep a long prefix ending shortly after the answer span
        win_start = max(0, span_char_start - WINDOW_CHARS)
        # snap to a word boundary
        if win_start > 0:
            sp = full.find(" ", win_start)
            win_start = sp + 1 if sp != -1 else win_start
        tail = full.find(" ", span_char_start + len(ans_in_text) + 200)
        win_end = tail if tail != -1 else min(len(full), span_char_start + len(ans_in_text) + 200)
        ctx = full[win_start:win_end]
        pos = span_char_start - win_start
        if ctx[pos:pos + len(ans_in_text)] != ans_in_text:
            continue
        # LARGE-POOL requirement: the answer must sit deep in the window so there is a big
        # uncontaminated pre-span control pool (the whole point of the long-context stress test).
        if pos < 1500:
            continue
        # distractor pool: collect short answers of matching token length
        if ans_in_text not in (p for p in pool):
            pool.append(ans_in_text)
        cand = [x for x in pool
                if len(tok.encode(x, add_special_tokens=False)) == len(atok)
                and x.lower() != ans_in_text.lower() and x.lower() not in ctx.lower()
                and first_tok(tok, x) != first_tok(tok, ans_in_text)]
        if not cand:
            continue
        distr = rng.choice(cand)
        corrupt = ctx[:pos] + distr + ctx[pos + len(ans_in_text):]
        items.append({"pre": "Read the document and answer the question with the exact answer span.\n\nDocument: ",
                      "ctx": ctx, "corrupt": corrupt,
                      "post": f"\n\nQuestion: {ex['question']['text']}\nAnswer:",
                      "start": pos, "span_text": ans_in_text, "distr_text": distr,
                      "tgt": first_tok(tok, ans_in_text)})
    return items


BUILDERS = {"hotpot": build_hotpot, "gsm8k": build_gsm8k, "nq": build_nq}


# ----------------------------- cut + null engine (task-agnostic) -----------------------------

def run_cell(model, tok, L, items, max_valid, n_null, n_control, max_cut, rng):
    recs = []
    nv = ncorr = nseen = 0
    dev = ce.model_input_device(model)
    for it in items:
        if nv >= max_valid:
            break
        nseen += 1
        ec = e4.encode(tok, dev, it["pre"], it["ctx"], it["post"], it["start"], it["span_text"])
        es = e4.encode(tok, dev, it["pre"], it["corrupt"], it["post"], it["start"], it["distr_text"])
        if ec is None or es is None or ec.prompt_len != es.prompt_len or ec.evidence_positions != es.evidence_positions:
            continue
        tgt = it["tgt"]
        clean_p, c_arg, ch = e4.target_prob(model, ec, tgt, L, True)
        scrub_p, s_arg, sh = e4.target_prob(model, es, tgt, L, True)
        if c_arg == tgt:
            ncorr += 1
        harm = clean_p - scrub_p
        if not (c_arg == tgt and harm >= HARM):
            continue
        nv += 1
        span = ec.evidence_positions
        span_min = min(span)
        pre_len = len(tok(it["pre"], add_special_tokens=False)["input_ids"])
        diff = np.linalg.norm(ch - sh, axis=1)
        controls = [p for p in range(pre_len, span_min) if p not in span and diff[p] <= 1e-3]
        n_ctrl = min(n_control, len(controls))
        controls = rng.sample(controls, n_ctrl) if n_ctrl > 0 else []
        null_pool = sorted(set(span) | set(controls))
        # greedy dual cut over span
        chosen, remaining, cut = [], list(span), []
        while remaining and len(chosen) < max_cut:
            best, bm, bs = None, -math.inf, None
            for pp in remaining:
                rs, as_, ra, aa = e4.sc(model, L, ec, es, ch, sh, chosen + [pp], tgt, clean_p, scrub_p, harm)
                mm = min(rs if pd.notna(rs) else -9, as_ if pd.notna(as_) else -9)
                if mm > bm:
                    bm, best, bs = mm, pp, (rs, as_, ra, aa)
            chosen.append(best); remaining.remove(best)
            if e4.qual(*bs, tgt):
                cut = list(chosen); break
        found = len(cut) > 0
        k = len(cut)
        null_big = null_ctrl = math.nan
        if found:
            if len(null_pool) >= k:
                q = sum(int(e4.qual(*e4.sc(model, L, ec, es, ch, sh, rng.sample(null_pool, k), tgt, clean_p, scrub_p, harm), tgt)) for _ in range(n_null))
                null_big = q / n_null
            if len(controls) >= k:
                q = sum(int(e4.qual(*e4.sc(model, L, ec, es, ch, sh, rng.sample(controls, k), tgt, clean_p, scrub_p, harm), tgt)) for _ in range(n_null))
                null_ctrl = q / n_null
        recs.append({"n_ev": len(span), "n_pool": len(null_pool), "cut_found": found,
                     "cut_size": float(k) if found else math.nan, "narrow": bool(found and k <= 2),
                     "null_enlarged": null_big, "null_control_only": null_ctrl, "harm": harm})
        if nv % 15 == 0:
            print(f"      valid={nv} (seen {nseen}, clean_correct {ncorr})", flush=True)
    return pd.DataFrame(recs), nseen, ncorr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--task", required=True, choices=list(BUILDERS))
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--shards", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--n-items", type=int, default=600)
    ap.add_argument("--max-valid", type=int, default=60)
    ap.add_argument("--layer-label", default="half")
    ap.add_argument("--n-null", type=int, default=12)
    ap.add_argument("--n-control", type=int, default=16)
    ap.add_argument("--max-cut", type=int, default=4)
    ap.add_argument("--tag", default="ext5")
    args = ap.parse_args()
    ws = Path(args.workspace).resolve()
    spec = ce.MODEL_SPECS[args.model_key]
    print(f"[ext5:{args.task}] loading {spec['model_id']} ...", flush=True)
    model, tok = ce.load_model_and_tokenizer(str(spec["model_id"]))
    L = ce.resolve_layer_index(len(ce.resolve_decoder_layers(model)), args.layer_label)
    rng = random.Random(zlib.crc32(f"{args.task}|{args.model_key}".encode()) & 0xFFFFFFFF)
    cell: Dict[str, Any] = {"task": args.task, "model_key": args.model_key}
    try:
        for shard in args.shards:
            items = BUILDERS[args.task](tok, args.n_items, shard)
            print(f"[ext5:{args.task}] {args.model_key} shard{shard}: {len(items)} items", flush=True)
            df, nseen, ncorr = run_cell(model, tok, L, items, args.max_valid, args.n_null,
                                        args.n_control, args.max_cut, rng)
            df.to_csv(ws / "custom_outputs" / f"{args.tag}_{args.task}_{args.model_key}_shard{shard}.csv", index=False)
            fnd = df[df["cut_found"]] if len(df) else df
            s = {"n_seen": nseen, "n_clean_correct": ncorr, "n_valid": int(len(df)),
                 "cut_found_rate": float(df["cut_found"].mean()) if len(df) else math.nan,
                 "narrow_rate": float(df["narrow"].mean()) if len(df) else math.nan,
                 "mean_cut_size": float(fnd["cut_size"].mean()) if len(fnd) else math.nan,
                 "mean_n_ev": float(df["n_ev"].mean()) if len(df) else math.nan,
                 "mean_n_pool": float(df["n_pool"].mean()) if len(df) else math.nan,
                 "mean_null_enlarged": float(fnd["null_enlarged"].mean()) if len(fnd) else math.nan,
                 "mean_null_control_only": float(fnd["null_control_only"].mean()) if len(fnd) else math.nan}
            cell[f"shard{shard}"] = s
            print(f"  [{args.task}/{args.model_key}/shard{shard}] valid={s['n_valid']} cut_found={s['cut_found_rate']:.2f} "
                  f"narrow={s['narrow_rate']:.2f} size={s['mean_cut_size']:.2f} pool={s['mean_n_pool']:.1f} "
                  f"null={s['mean_null_enlarged']:.3f} ctrl={s['mean_null_control_only']:.3f}", flush=True)
    finally:
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    (ws / "custom_outputs" / f"{args.tag}_{args.task}_{args.model_key}_summary.json").write_text(json.dumps(cell, indent=2), encoding="utf-8")
    print(f"[ext5:{args.task}] DONE {args.model_key}")


if __name__ == "__main__":
    main()
