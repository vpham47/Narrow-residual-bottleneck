"""This project — Extension 4: external real-data clean-vs-corrupted cut (SQuAD).

Moves the minimal-causal-cut test off the synthetic benchmark onto real text, preserving
the EXACT scientific object (token-aligned clean vs corrupted, known evidence span,
single-token answer, dual restore+ablate cut + permutation null).

Construction per item (real SQuAD context + question):
  - gold answer span S (string + char offset) from SQuAD.
  - distractor D = a same-token-length entity (another answer / noun phrase) so the
    corrupted context stays TOKEN-ALIGNED with the clean one.
  - 2-option MC: "A) {gold}\nB) {distractor}\nAnswer with A or B.\nAnswer:" -> single token A/B.
  - CLEAN context: original (supports gold -> answer A).
  - CORRUPTED context: gold span S replaced by D (now supports distractor -> answer B).
  - relevant evidence positions = the answer-span tokens in the context.
The model must read the real passage to answer; the corruption flips the supported option.

We keep only items where: (a) the clean span and distractor tokenize to the same length
(alignment), (b) the model answers the clean item correctly (A), (c) corruption does harm
(>=0.20 on A). Then we run the position-level greedy min-cut + permutation null over the
evidence-span positions, exactly as in Phase 2.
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
import phase2_finer_cut as p2

THR = 0.8
HARM = 0.20
OPTIONS = ["A", "B"]


@dataclass
class ExtPrompt:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    prompt_len: int
    evidence_positions: List[int]


def build_prompt_text(context: str, question: str, optA: str, optB: str) -> Tuple[str, str]:
    pre = (f"Read the passage and answer with a single letter.\n\nPassage: ")
    post = (f"\n\nQuestion: {question}\nA) {optA}\nB) {optB}\nAnswer with A or B.\nAnswer:")
    return pre, post


def encode_with_span(tok, device, pre: str, context: str, post: str, span_char_start: int, span_text: str,
                     gold_text: Optional[str] = None) -> Optional[ExtPrompt]:
    """Encode pre+context+post; record token positions covering the answer span in context.

    Evidence positions include BOTH the context answer-span AND, if `gold_text` is given,
    its restatement inside the answer options (post). In MC-over-passage the gold string
    appears in the options too, giving a redundant evidence path: the context span is then
    sufficient-but-not-necessary. To find a genuine dual cut we must let the search reach
    both copies."""
    full = pre + context + post
    enc = tok(full, return_tensors=None, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    # char range of the context span within `full`
    span_start = len(pre) + span_char_start
    span_end = span_start + len(span_text)
    ev_positions = [i for i, (a, b) in enumerate(offsets) if (b > span_start and a < span_end)]
    # also include the gold restatement in the options (search within `post`)
    if gold_text:
        post_abs = len(pre) + len(context)
        idx = post.find(gold_text)
        if idx >= 0:
            gs = post_abs + idx
            ge = gs + len(gold_text)
            ev_positions += [i for i, (a, b) in enumerate(offsets) if (b > gs and a < ge)]
            ev_positions = sorted(set(ev_positions))
    if not ev_positions:
        return None
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    attn = torch.ones_like(input_ids)
    pos = ce.compute_position_ids(attn).to(device)
    return ExtPrompt(input_ids=input_ids, attention_mask=attn, position_ids=pos,
                     prompt_len=len(ids), evidence_positions=ev_positions)


def restricted_AB(logits, tok) -> Dict[str, float]:
    ids = {}
    for o in OPTIONS:
        for cand in [o, f" {o}"]:
            t = tok.encode(cand, add_special_tokens=False)
            if len(t) == 1:
                ids[o] = t[0]; break
    scores = torch.tensor([float(logits[ids[o]]) for o in OPTIONS])
    p = torch.softmax(scores, dim=0).tolist()
    return {o: float(x) for o, x in zip(OPTIONS, p)}


def probs_and_hidden(model, ep: ExtPrompt, tok, layer_idx: int):
    with torch.no_grad():
        out = model(input_ids=ep.input_ids, attention_mask=ep.attention_mask,
                    position_ids=ep.position_ids, output_hidden_states=True, use_cache=False, return_dict=True)
    logits = out.logits[0, ep.prompt_len - 1].float()
    probs = restricted_AB(logits, tok)
    hid = out.hidden_states[layer_idx][0].detach().float().cpu().numpy().astype(np.float32)
    return probs, hid


def patch_positions(model, ep_target: ExtPrompt, tok, layer_idx, positions, source_hidden):
    decoder = ce.resolve_decoder_layers(model)
    device = ce.model_input_device(model)
    src = torch.tensor(source_hidden[list(positions), :], device=device)
    state = {"done": False}
    def preh(module, args, kwargs):
        if state["done"]:
            return None
        h = args[0] if args else kwargs.get("hidden_states")
        if not torch.is_tensor(h) or h.ndim != 3 or int(h.shape[1]) != ep_target.prompt_len:
            return None
        h = h.clone(); h[0, list(positions), :] = src.to(dtype=h.dtype)
        state["done"] = True
        if args:
            return (h, *args[1:]), kwargs
        kwargs = dict(kwargs); kwargs["hidden_states"] = h; return args, kwargs
    handle = decoder[layer_idx].register_forward_pre_hook(preh, with_kwargs=True)
    try:
        with torch.no_grad():
            out = model(input_ids=ep_target.input_ids, attention_mask=ep_target.attention_mask,
                        position_ids=ep_target.position_ids, use_cache=False, return_dict=True)
    finally:
        handle.remove()
    return restricted_AB(out.logits[0, ep_target.prompt_len - 1].float(), tok)


def scores(model, tok, layer_idx, ep_clean, ep_scrub, clean_hid, scrub_hid, positions, target, clean_p, scrub_p, harm):
    restored = patch_positions(model, ep_scrub, tok, layer_idx, positions, clean_hid)
    ablated = patch_positions(model, ep_clean, tok, layer_idx, positions, scrub_hid)
    ra = max(restored.items(), key=lambda kv: (kv[1], kv[0]))[0]
    aa = max(ablated.items(), key=lambda kv: (kv[1], kv[0]))[0]
    rs = ce.normalized_delta(float(restored[target]) - scrub_p, harm)
    as_ = ce.normalized_delta(clean_p - float(ablated[target]), harm)
    return rs, as_, ra, aa


def qual(rs, as_, ra, aa, t):
    return bool(pd.notna(rs) and pd.notna(as_) and rs >= THR and as_ >= THR and ra == t and aa != t)


def build_items(tok, n_target: int, seed_offset: int = 0):
    from datasets import load_dataset
    ds = load_dataset("rajpurkar/squad", split="validation")
    items = []
    # collect a pool of short single-ish answers to use as distractors
    rng = random.Random(20240614 + seed_offset)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    pool_answers = []
    for i in idxs[:2000]:
        a = ds[i]["answers"]["text"][0]
        if 1 <= len(tok.encode(a, add_special_tokens=False)) <= 4:
            pool_answers.append(a)
    for i in idxs:
        if len(items) >= n_target:
            break
        ex = ds[i]
        gold = ex["answers"]["text"][0]
        start = ex["answers"]["answer_start"][0]
        ctx = ex["context"]
        if ctx[start:start+len(gold)] != gold:
            continue
        gtok = tok.encode(gold, add_special_tokens=False)
        if not (1 <= len(gtok) <= 4):
            continue
        # find a token-length-matched distractor not equal to gold and not a substring of ctx
        cand = [d for d in pool_answers if len(tok.encode(d, add_special_tokens=False)) == len(gtok)
                and d.lower() != gold.lower() and d.lower() not in ctx.lower()]
        if not cand:
            continue
        distractor = rng.choice(cand)
        # randomize which option is gold to balance A/B
        gold_is_A = bool(rng.getrandbits(1))
        optA, optB = (gold, distractor) if gold_is_A else (distractor, gold)
        gold_letter = "A" if gold_is_A else "B"
        distr_letter = "B" if gold_is_A else "A"
        # corrupted context: replace gold span with distractor
        corrupt_ctx = ctx[:start] + distractor + ctx[start+len(gold):]
        items.append({"context": ctx, "corrupt_context": corrupt_ctx, "question": ex["question"],
                      "optA": optA, "optB": optB, "gold_letter": gold_letter, "distr_letter": distr_letter,
                      "gold": gold, "distractor": distractor, "span_char_start": start, "span_text": gold,
                      "distr_char_start": start, "distr_text": distractor})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model-key", default="qwen_instruct_7b")
    ap.add_argument("--n-items", type=int, default=200)
    ap.add_argument("--max-valid", type=int, default=40)
    ap.add_argument("--layer-label", default="half")
    ap.add_argument("--n-null", type=int, default=10)
    ap.add_argument("--tag", default="ext4")
    args = ap.parse_args()
    ws = Path(args.workspace).resolve()

    spec = ce.MODEL_SPECS[args.model_key]
    print(f"[ext4] loading {spec['model_id']} ...", flush=True)
    model, tok = ce.load_model_and_tokenizer(str(spec["model_id"]))
    items = build_items(tok, args.n_items)
    print(f"[ext4] built {len(items)} aligned SQuAD MC items", flush=True)
    decoder = ce.resolve_decoder_layers(model)
    L = ce.resolve_layer_index(len(decoder), args.layer_label)
    dev = ce.model_input_device(model)
    rng = random.Random(zlib.crc32(f"{args.model_key}|ext4".encode()) & 0xFFFFFFFF)

    records: List[Dict[str, Any]] = []
    nv = 0
    n_clean_correct = 0
    n_seen = 0
    try:
        for it in items:
            if nv >= args.max_valid:
                break
            n_seen += 1
            pre, post = build_prompt_text(it["context"], it["question"], it["optA"], it["optB"])
            pre_c, post_c = build_prompt_text(it["corrupt_context"], it["question"], it["optA"], it["optB"])
            # clean: context shows gold, options show gold -> include both copies as candidates.
            # corrupt: context shows distractor, options still show gold -> align on the same
            #   token positions (distractor span in ctx + gold span in options).
            ep_clean = encode_with_span(tok, dev, pre, it["context"], post, it["span_char_start"], it["span_text"], gold_text=it["gold"])
            ep_scrub = encode_with_span(tok, dev, pre_c, it["corrupt_context"], post_c, it["distr_char_start"], it["distr_text"], gold_text=it["gold"])
            if ep_clean is None or ep_scrub is None:
                continue
            if ep_clean.prompt_len != ep_scrub.prompt_len or ep_clean.evidence_positions != ep_scrub.evidence_positions:
                continue  # require strict token alignment
            target = it["gold_letter"]
            cp, ch = probs_and_hidden(model, ep_clean, tok, L)
            sp, sh = probs_and_hidden(model, ep_scrub, tok, L)
            clean_arg = max(cp.items(), key=lambda kv: (kv[1], kv[0]))[0]
            if clean_arg == target:
                n_clean_correct += 1
            clean_p, scrub_p = float(cp[target]), float(sp[target])
            harm = clean_p - scrub_p
            if not (clean_arg == target and harm >= HARM):
                continue
            nv += 1
            ev = ep_clean.evidence_positions
            # greedy min-cut over evidence-span positions
            chosen, remaining, cut = [], list(ev), []
            while remaining and len(chosen) < 6:
                best, bestmin, bestsc = None, -math.inf, None
                for pp in remaining:
                    rs, as_, ra, aa = scores(model, tok, L, ep_clean, ep_scrub, ch, sh, chosen+[pp], target, clean_p, scrub_p, harm)
                    m = min(rs if pd.notna(rs) else -9, as_ if pd.notna(as_) else -9)
                    if m > bestmin:
                        bestmin, best, bestsc = m, pp, (rs, as_, ra, aa)
                chosen.append(best); remaining.remove(best)
                if qual(*bestsc, target):
                    cut = list(chosen); break
            found = len(cut) > 0
            null_q = math.nan
            if found:
                q = 0
                pool = ev
                for _ in range(args.n_null):
                    if len(pool) < len(cut):
                        break
                    samp = rng.sample(pool, len(cut))
                    rs, as_, ra, aa = scores(model, tok, L, ep_clean, ep_scrub, ch, sh, samp, target, clean_p, scrub_p, harm)
                    q += int(qual(rs, as_, ra, aa, target))
                null_q = q / args.n_null
            records.append({"question": it["question"][:60], "n_evidence_pos": len(ev),
                            "cut_found": found, "cut_size": float(len(cut)) if found else math.nan,
                            "narrow": bool(found and len(cut) <= 2), "null": null_q, "harm": harm})
            print(f"    [{nv}] ev={len(ev)} cut_found={found} size={len(cut)} null={null_q} harm={harm:.2f}", flush=True)
    finally:
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(records)
    df.to_csv(ws / "custom_outputs" / f"{args.tag}_{args.model_key}.csv", index=False)
    found = df[df["cut_found"]] if len(df) else df
    summ = {
        "model_key": args.model_key, "dataset": "squad_validation_MC", "n_items_seen": n_seen,
        "n_clean_correct": n_clean_correct, "n_valid": int(len(df)),
        "cut_found_rate": float(df["cut_found"].mean()) if len(df) else math.nan,
        "narrow_rate": float(df["narrow"].mean()) if len(df) else math.nan,
        "mean_cut_size": float(found["cut_size"].mean()) if len(found) else math.nan,
        "mean_evidence_pos": float(df["n_evidence_pos"].mean()) if len(df) else math.nan,
        "mean_null": float(found["null"].mean()) if len(found) else math.nan,
    }
    (ws / "custom_outputs" / f"{args.tag}_{args.model_key}_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(f"\n=== EXT4 external SQuAD-MC cut: {args.model_key} ===")
    print(f"  items_seen={summ['n_items_seen']} clean_correct={summ['n_clean_correct']} valid={summ['n_valid']}")
    print(f"  cut_found={summ['cut_found_rate']:.2f} narrow={summ['narrow_rate']:.2f} mean_size={summ['mean_cut_size']:.2f} "
          f"mean_evidence_pos={summ['mean_evidence_pos']:.1f} null={summ['mean_null']:.3f}")


if __name__ == "__main__":
    main()
