"""This project — Extension 4b: external free-form extractive QA cut (NO option redundancy).

Ext-4 (SQuAD-MC) found the strict narrow neck DILUTED because the gold answer was restated
in the answer options -> a redundant evidence path. Ext-4b removes that confound: free-form
extractive QA where the target is the GOLD answer's first token and the answer does NOT appear
in any option list. The ONLY evidence path to the answer is the context answer-span.

Per item (real SQuAD):
  - prompt = "Passage: {ctx}\n\nQuestion: {q}\nAnswer:" ; target = first token of gold answer.
  - CLEAN ctx supports gold; CORRUPTED ctx replaces the gold span with a token-aligned
    distractor whose first token differs from gold's first token.
  - evidence positions = the gold-span tokens in the context (no options to leak through).
  - keep items where clean argmax-over-vocab-first-token == gold first token AND corruption
    does harm >= 0.20 on that token. Then greedy dual cut + permutation null over the span.

Cross-family + cross-pack-equivalent: we run multiple model families; "pack" robustness is
provided here by two disjoint SQuAD item shards (shard 0 / shard 1) acting as lexical packs.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

import custom_experiment as ce

THR = 0.8
HARM = 0.20


@dataclass
class EP:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    prompt_len: int
    evidence_positions: List[int]


def first_token_id(tok, text: str) -> Optional[int]:
    for cand in [" " + text, text]:
        ids = tok.encode(cand, add_special_tokens=False)
        if ids:
            return int(ids[0])
    return None


def encode(tok, device, pre: str, ctx: str, post: str, span_char_start: int, span_text: str) -> Optional[EP]:
    full = pre + ctx + post
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    s = len(pre) + span_char_start
    e = s + len(span_text)
    ev = [i for i, (a, b) in enumerate(offs) if (b > s and a < e)]
    if not ev:
        return None
    iid = torch.tensor([ids], dtype=torch.long, device=device)
    am = torch.ones_like(iid)
    pos = ce.compute_position_ids(am).to(device)
    return EP(iid, am, pos, len(ids), ev)


def target_prob(model, ep: EP, tok_id: int, layer_idx: int, want_hidden: bool):
    with torch.no_grad():
        out = model(input_ids=ep.input_ids, attention_mask=ep.attention_mask, position_ids=ep.position_ids,
                    output_hidden_states=want_hidden, use_cache=False, return_dict=True)
    logits = out.logits[0, ep.prompt_len - 1].float()
    probs = torch.softmax(logits, dim=-1)
    p = float(probs[tok_id])
    argmax_id = int(logits.argmax())
    hid = None
    if want_hidden:
        hid = out.hidden_states[layer_idx][0].detach().float().cpu().numpy().astype(np.float32)
    return p, argmax_id, hid


def patch(model, ep: EP, tok_id: int, layer_idx: int, positions, source_hidden):
    decoder = ce.resolve_decoder_layers(model)
    device = ce.model_input_device(model)
    src = torch.tensor(source_hidden[list(positions), :], device=device)
    st = {"d": False}
    def preh(module, args, kwargs):
        if st["d"]:
            return None
        h = args[0] if args else kwargs.get("hidden_states")
        if not torch.is_tensor(h) or h.ndim != 3 or int(h.shape[1]) != ep.prompt_len:
            return None
        h = h.clone(); h[0, list(positions), :] = src.to(dtype=h.dtype); st["d"] = True
        if args:
            return (h, *args[1:]), kwargs
        kwargs = dict(kwargs); kwargs["hidden_states"] = h; return args, kwargs
    hd = decoder[layer_idx].register_forward_pre_hook(preh, with_kwargs=True)
    try:
        with torch.no_grad():
            out = model(input_ids=ep.input_ids, attention_mask=ep.attention_mask, position_ids=ep.position_ids,
                        use_cache=False, return_dict=True)
    finally:
        hd.remove()
    logits = out.logits[0, ep.prompt_len - 1].float()
    return float(torch.softmax(logits, dim=-1)[tok_id]), int(logits.argmax())


def sc(model, L, ec, es, ch, sh, pos, tgt, clean_p, scrub_p, harm):
    rp, ra = patch(model, es, tgt, L, pos, ch)   # restore: clean->scrub
    ap, aa = patch(model, ec, tgt, L, pos, sh)   # ablate: scrub->clean
    rs = ce.normalized_delta(rp - scrub_p, harm)
    as_ = ce.normalized_delta(clean_p - ap, harm)
    return rs, as_, ra, aa


def qual(rs, as_, ra, aa, tgt):
    return bool(pd.notna(rs) and pd.notna(as_) and rs >= THR and as_ >= THR and ra == tgt and aa != tgt)


def build_items(tok, n_target, shard):
    from datasets import load_dataset
    ds = load_dataset("rajpurkar/squad", split="validation")
    rng = random.Random(7000 + shard)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    half = len(idxs) // 2
    idxs = idxs[:half] if shard == 0 else idxs[half:]
    pool = []
    for i in idxs[:2500]:
        a = ds[i]["answers"]["text"][0]
        if 1 <= len(tok.encode(" " + a, add_special_tokens=False)) <= 5:
            pool.append(a)
    items = []
    for i in idxs:
        if len(items) >= n_target:
            break
        ex = ds[i]; gold = ex["answers"]["text"][0]; start = ex["answers"]["answer_start"][0]; ctx = ex["context"]
        if ctx[start:start+len(gold)] != gold:
            continue
        gtok = tok.encode(gold, add_special_tokens=False)
        if not (1 <= len(gtok) <= 5):
            continue
        gold_ft = first_token_id(tok, gold)
        cand = [d for d in pool if len(tok.encode(d, add_special_tokens=False)) == len(gtok)
                and d.lower() != gold.lower() and d.lower() not in ctx.lower()
                and first_token_id(tok, d) != gold_ft]
        if not cand:
            continue
        distr = rng.choice(cand)
        corrupt = ctx[:start] + distr + ctx[start+len(gold):]
        items.append({"ctx": ctx, "corrupt": corrupt, "q": ex["question"], "gold": gold,
                      "distr": distr, "start": start, "gold_ft": gold_ft})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--shards", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--n-items", type=int, default=400)
    ap.add_argument("--max-valid", type=int, default=80)
    ap.add_argument("--layer-label", default="half")
    ap.add_argument("--n-null", type=int, default=10)
    ap.add_argument("--max-cut", type=int, default=4)
    ap.add_argument("--tag", default="ext4b")
    args = ap.parse_args()
    ws = Path(args.workspace).resolve()
    spec = ce.MODEL_SPECS[args.model_key]
    print(f"[ext4b] loading {spec['model_id']} ...", flush=True)
    model, tok = ce.load_model_and_tokenizer(str(spec["model_id"]))
    decoder = ce.resolve_decoder_layers(model)
    L = ce.resolve_layer_index(len(decoder), args.layer_label)
    dev = ce.model_input_device(model)
    rng = random.Random(zlib.crc32(f"{args.model_key}|ext4b".encode()) & 0xFFFFFFFF)
    pre = "Read the passage and answer the question with the exact answer span.\n\nPassage: "
    cell_summ: Dict[str, Any] = {}
    try:
        for shard in args.shards:
            items = build_items(tok, args.n_items, shard)
            print(f"[ext4b] shard {shard}: {len(items)} items", flush=True)
            recs = []
            nv = ncorr = nseen = 0
            for it in items:
                if nv >= args.max_valid:
                    break
                nseen += 1
                post = f"\n\nQuestion: {it['q']}\nAnswer:"
                ec = encode(tok, dev, pre, it["ctx"], post, it["start"], it["gold"])
                es = encode(tok, dev, pre, it["corrupt"], post, it["start"], it["distr"])
                if ec is None or es is None or ec.prompt_len != es.prompt_len or ec.evidence_positions != es.evidence_positions:
                    continue
                tgt = it["gold_ft"]
                clean_p, c_arg, ch = target_prob(model, ec, tgt, L, True)
                scrub_p, s_arg, sh = target_prob(model, es, tgt, L, True)
                clean_correct = (c_arg == tgt)
                if clean_correct:
                    ncorr += 1
                harm = clean_p - scrub_p
                if not (clean_correct and harm >= HARM):
                    continue
                nv += 1
                ev = ec.evidence_positions
                chosen, remaining, cut = [], list(ev), []
                while remaining and len(chosen) < args.max_cut:
                    best, bm, bs = None, -math.inf, None
                    for pp in remaining:
                        rs, as_, ra, aa = sc(model, L, ec, es, ch, sh, chosen+[pp], tgt, clean_p, scrub_p, harm)
                        m = min(rs if pd.notna(rs) else -9, as_ if pd.notna(as_) else -9)
                        if m > bm:
                            bm, best, bs = m, pp, (rs, as_, ra, aa)
                    chosen.append(best); remaining.remove(best)
                    if qual(*bs, tgt):
                        cut = list(chosen); break
                found = len(cut) > 0
                nullq = math.nan
                if found and len(ev) >= len(cut):
                    q = 0
                    for _ in range(args.n_null):
                        samp = rng.sample(ev, len(cut))
                        rs, as_, ra, aa = sc(model, L, ec, es, ch, sh, samp, tgt, clean_p, scrub_p, harm)
                        q += int(qual(rs, as_, ra, aa, tgt))
                    nullq = q / args.n_null
                recs.append({"shard": shard, "n_ev": len(ev), "cut_found": found,
                             "cut_size": float(len(cut)) if found else math.nan,
                             "narrow": bool(found and len(cut) <= 2), "null": nullq, "harm": harm})
                if nv % 20 == 0:
                    print(f"    shard{shard} valid={nv} (seen {nseen}, clean_correct {ncorr})", flush=True)
            df = pd.DataFrame(recs)
            df.to_csv(ws / "custom_outputs" / f"{args.tag}_{args.model_key}_shard{shard}.csv", index=False)
            fnd = df[df["cut_found"]] if len(df) else df
            cell_summ[f"shard{shard}"] = {
                "n_seen": nseen, "n_clean_correct": ncorr, "n_valid": int(len(df)),
                "cut_found_rate": float(df["cut_found"].mean()) if len(df) else math.nan,
                "narrow_rate": float(df["narrow"].mean()) if len(df) else math.nan,
                "mean_cut_size": float(fnd["cut_size"].mean()) if len(fnd) else math.nan,
                "mean_n_ev": float(df["n_ev"].mean()) if len(df) else math.nan,
                "mean_null": float(fnd["null"].mean()) if len(fnd) else math.nan,
            }
            s = cell_summ[f"shard{shard}"]
            print(f"  [shard{shard}] valid={s['n_valid']} cut_found={s['cut_found_rate']:.2f} "
                  f"narrow={s['narrow_rate']:.2f} size={s['mean_cut_size']:.2f} n_ev={s['mean_n_ev']:.1f} null={s['mean_null']:.3f}", flush=True)
    finally:
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    cell_summ["model_key"] = args.model_key
    (ws / "custom_outputs" / f"{args.tag}_{args.model_key}_summary.json").write_text(json.dumps(cell_summ, indent=2), encoding="utf-8")
    print(f"[ext4b] DONE {args.model_key}")


if __name__ == "__main__":
    main()
