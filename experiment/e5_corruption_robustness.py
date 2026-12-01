"""This project -- E5: corruption-method robustness ablation.

Closes: "the whole causal setup depends on your length-matched span-swap corruption --
does the cut move if you corrupt differently?" (experiment_plan.md, Tier 2, E5).

Reuses the exact task-agnostic dual-score primitives already validated on real data
(ext4b_freeform_qa.{encode,target_prob,sc,qual}) and SQuAD as the single dataset (per the
plan's "1 dataset" scope), but builds THREE parallel corruptions of the SAME underlying
item (same passage/question/gold answer), differing only in how the gold span is replaced:

  1. length-matched semantic distractor (the paper's existing default): another SQuAD
     gold answer of the same token length, from a DIFFERENT, unrelated passage.
  2. random-token corruption: k random vocabulary tokens (k = gold's token length),
     decoded to text -- noise, not a real word at all.
  3. adjacent / near-miss distractor: a real word/phrase of the same token length drawn
     from the SAME passage, as close as possible (by character distance) to the gold
     span -- the hardest, most contextually confusable corruption.

Because all three corruptions are applied to the SAME clean context at the SAME character
span, the clean encoding `ec` (and its evidence_positions, the cut-search candidate pool)
is IDENTICAL across all three methods for a given item -- only the corrupted/scrubbed side
differs. This makes cut LOCATION directly comparable (same position indices) across
methods without any alignment bookkeeping beyond the existing per-item
ec.evidence_positions == es.evidence_positions guard already used throughout ext4c/ext5.

For items valid+found under ALL THREE methods, reports:
  - per-method cut-found rate, mean size, null rates (mirrors ext4c's enlarged-pool /
    control-only null design).
  - pairwise Jaccard overlap of the located cut's position-set between methods.
  - cut-size difference statistics between methods.

Outputs one CSV per (model, shard) under custom_outputs/e5_* (one row per item, with
per-method columns) and a summary JSON. Run via run_e5.sh.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import zlib
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

import custom_experiment as ce
import ext4b_freeform_qa as e4

HARM = 0.20
METHODS = ["lengthmatched", "random", "nearmiss"]


# ----------------------------- item building (3 parallel corruptions) -----------------------------

def random_token_string(tok, k: int, rng: random.Random, tries: int = 20) -> Optional[str]:
    """k random (non-special) vocab token ids, decoded to text; retries if the decoded
    text doesn't round-trip to exactly k tokens standalone (a cheap pre-filter -- the
    authoritative check is still the in-context evidence_positions match downstream)."""
    special_ids = set(tok.all_special_ids or [])
    vocab_n = len(tok)
    for _ in range(tries):
        ids = []
        ok = True
        for _ in range(k):
            tid = rng.randrange(vocab_n)
            if tid in special_ids:
                ok = False
                break
            ids.append(tid)
        if not ok:
            continue
        text = tok.decode(ids).strip()
        if not text:
            continue
        if len(tok.encode(text, add_special_tokens=False)) != k:
            continue
        return text
    return None


WORD_RE = re.compile(r"\S+")


def nearest_same_passage_distractor(tok, ctx: str, start: int, gold: str, k: int,
                                    gold_ft: int, max_window: int = 6) -> Optional[str]:
    """Closest-by-character-distance real word/phrase elsewhere in the SAME passage, of
    the same standalone token length -- the hardest, most contextually confusable
    corruption (same topic, just wrong). Slides a window of 1..max_window whitespace
    words across the passage (rather than a single greedy regex) so every possible
    same-length span is considered, not just whichever a greedy match happens to grab."""
    end = start + len(gold)
    words = [(m.start(), m.end()) for m in WORD_RE.finditer(ctx)]
    n = len(words)
    candidates = []
    for i in range(n):
        text_start = words[i][0]
        for w in range(1, max_window + 1):
            j = i + w - 1
            if j >= n:
                break
            text_end = words[j][1]
            text = ctx[text_start:text_end]
            if text.lower() == gold.lower():
                continue
            if text_start < end and text_end > start:  # overlaps the gold span
                continue
            if len(tok.encode(text, add_special_tokens=False)) != k:
                continue
            if e4.first_token_id(tok, text) == gold_ft:
                continue
            dist = min(abs(text_start - end), abs(start - text_end))
            candidates.append((dist, text))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


def build_items(tok, n_target: int, shard: int) -> List[Dict[str, Any]]:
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
        ex = ds[i]
        gold = ex["answers"]["text"][0]
        start = ex["answers"]["answer_start"][0]
        ctx = ex["context"]
        if ctx[start:start + len(gold)] != gold:
            continue
        gtok = tok.encode(gold, add_special_tokens=False)
        k = len(gtok)
        if not (1 <= k <= 5):
            continue
        gold_ft = e4.first_token_id(tok, gold)

        cand1 = [d for d in pool if len(tok.encode(d, add_special_tokens=False)) == k
                 and d.lower() != gold.lower() and d.lower() not in ctx.lower()
                 and e4.first_token_id(tok, d) != gold_ft]
        if not cand1:
            continue
        distr_lengthmatched = rng.choice(cand1)

        distr_random = random_token_string(tok, k, rng)
        if distr_random is None or distr_random.lower() == gold.lower():
            continue

        distr_nearmiss = nearest_same_passage_distractor(tok, ctx, start, gold, k, gold_ft)
        if distr_nearmiss is None:
            continue

        items.append({
            "ctx": ctx, "q": ex["question"], "gold": gold, "start": start, "gold_ft": gold_ft,
            "corrupt_lengthmatched": ctx[:start] + distr_lengthmatched + ctx[start + len(gold):],
            "distr_lengthmatched": distr_lengthmatched,
            "corrupt_random": ctx[:start] + distr_random + ctx[start + len(gold):],
            "distr_random": distr_random,
            "corrupt_nearmiss": ctx[:start] + distr_nearmiss + ctx[start + len(gold):],
            "distr_nearmiss": distr_nearmiss,
        })
    return items


# ----------------------------- per-item, cross-method evaluation -----------------------------

def evaluate_item(*, model, tok, dev, L, item: Dict[str, Any], n_null: int, n_control: int,
                  max_cut: int, rng: random.Random) -> Dict[str, Any]:
    pre = "Read the passage and answer the question with the exact answer span.\n\nPassage: "
    post = f"\n\nQuestion: {item['q']}\nAnswer:"
    ec = e4.encode(tok, dev, pre, item["ctx"], post, item["start"], item["gold"])
    if ec is None:
        return {"clean_ok": False}
    tgt = item["gold_ft"]
    clean_p, c_arg, ch = e4.target_prob(model, ec, tgt, L, True)
    if c_arg != tgt:
        return {"clean_ok": False}
    span = ec.evidence_positions
    span_min = min(span)
    pre_len = len(tok(pre, add_special_tokens=False)["input_ids"])

    out: Dict[str, Any] = {"clean_ok": True, "n_ev": len(span)}
    for method in METHODS:
        corrupt_key, distr_key = f"corrupt_{method}", f"distr_{method}"
        es = e4.encode(tok, dev, pre, item[corrupt_key], post, item["start"], item[distr_key])
        if es is None or es.prompt_len != ec.prompt_len or es.evidence_positions != span:
            out[method] = {"valid": False, "reason": "misaligned"}
            continue
        scrub_p, s_arg, sh = e4.target_prob(model, es, tgt, L, True)
        harm = clean_p - scrub_p
        if harm < HARM:
            out[method] = {"valid": False, "reason": "insufficient_harm", "harm": harm}
            continue

        chosen: List[int] = []
        remaining = list(span)
        cut: List[int] = []
        while remaining and len(chosen) < max_cut:
            best, bm, bs = None, -math.inf, None
            for pp in remaining:
                rs, as_, ra, aa = e4.sc(model, L, ec, es, ch, sh, chosen + [pp], tgt, clean_p, scrub_p, harm)
                m = min(rs if pd.notna(rs) else -9, as_ if pd.notna(as_) else -9)
                if m > bm:
                    bm, best, bs = m, pp, (rs, as_, ra, aa)
            chosen.append(best)
            remaining.remove(best)
            if e4.qual(*bs, tgt):
                cut = list(chosen)
                break
        found = len(cut) > 0
        k = len(cut)
        null_enlarged = null_ctrl = math.nan
        if found:
            diff = np.linalg.norm(ch - sh, axis=1)
            control_candidates = [p for p in range(pre_len, span_min) if p not in span and diff[p] <= 1e-3]
            n_ctrl = min(n_control, len(control_candidates))
            controls = rng.sample(control_candidates, n_ctrl) if n_ctrl > 0 else []
            null_pool = sorted(set(span) | set(controls))
            if len(null_pool) >= k:
                q = 0
                for _ in range(n_null):
                    samp = rng.sample(null_pool, k)
                    rs, as_, ra, aa = e4.sc(model, L, ec, es, ch, sh, samp, tgt, clean_p, scrub_p, harm)
                    q += int(e4.qual(rs, as_, ra, aa, tgt))
                null_enlarged = q / n_null
            if len(controls) >= k:
                q = 0
                for _ in range(n_null):
                    samp = rng.sample(controls, k)
                    rs, as_, ra, aa = e4.sc(model, L, ec, es, ch, sh, samp, tgt, clean_p, scrub_p, harm)
                    q += int(e4.qual(rs, as_, ra, aa, tgt))
                null_ctrl = q / n_null
        out[method] = {
            "valid": True, "harm": harm, "cut_found": found,
            "cut_size": float(k) if found else math.nan,
            "cut_positions": cut if found else [],
            "null_enlarged": null_enlarged, "null_control_only": null_ctrl,
        }
    return out


def jaccard(a: List[int], b: List[int]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


# ----------------------------- per-shard driver -----------------------------

def run_shard(*, model, tok, dev, L, items, max_valid, n_null, n_control, max_cut, rng):
    records: List[Dict[str, Any]] = []
    overlap_records: List[Dict[str, Any]] = []
    n_valid_all3 = 0
    n_seen = 0
    for item in items:
        if n_valid_all3 >= max_valid:
            break
        n_seen += 1
        res = evaluate_item(model=model, tok=tok, dev=dev, L=L, item=item, n_null=n_null,
                            n_control=n_control, max_cut=max_cut, rng=rng)
        if not res.get("clean_ok"):
            continue
        rec: Dict[str, Any] = {"n_ev": res["n_ev"]}
        for method in METHODS:
            m = res.get(method, {"valid": False})
            rec[f"{method}_valid"] = m.get("valid", False)
            rec[f"{method}_harm"] = m.get("harm", math.nan)
            rec[f"{method}_cut_found"] = m.get("cut_found", False)
            rec[f"{method}_cut_size"] = m.get("cut_size", math.nan)
            rec[f"{method}_cut_positions"] = json.dumps(m.get("cut_positions", []))
            rec[f"{method}_null_enlarged"] = m.get("null_enlarged", math.nan)
            rec[f"{method}_null_control_only"] = m.get("null_control_only", math.nan)
        records.append(rec)

        all3_found = all(res.get(m, {}).get("cut_found") for m in METHODS)
        if all3_found:
            n_valid_all3 += 1
            positions = {m: res[m]["cut_positions"] for m in METHODS}
            sizes = {m: res[m]["cut_size"] for m in METHODS}
            for a, b in combinations(METHODS, 2):
                overlap_records.append({
                    "method_a": a, "method_b": b,
                    "jaccard": jaccard(positions[a], positions[b]),
                    "size_diff": sizes[b] - sizes[a],
                })
    return pd.DataFrame(records), pd.DataFrame(overlap_records), n_seen, n_valid_all3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--shards", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--n-items", type=int, default=400)
    ap.add_argument("--max-valid", type=int, default=30,
                    help="cap on items valid+found under ALL THREE methods, per shard "
                         "(2 shards -> plan's target of ~40-60 total)")
    ap.add_argument("--layer-label", default="half")
    ap.add_argument("--n-null", type=int, default=15)
    ap.add_argument("--n-control", type=int, default=16)
    ap.add_argument("--max-cut", type=int, default=6)
    ap.add_argument("--tag", default="e5")
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    spec = ce.MODEL_SPECS[args.model_key]
    print(f"[e5] loading {spec['model_id']} ...", flush=True)
    model, tok = ce.load_model_and_tokenizer(str(spec["model_id"]))
    dev = ce.model_input_device(model)
    L = ce.resolve_layer_index(len(ce.resolve_decoder_layers(model)), args.layer_label)
    rng = random.Random(zlib.crc32(f"e5|{args.model_key}".encode()) & 0xFFFFFFFF)

    cell: Dict[str, Any] = {"model_key": args.model_key, "model_family": spec["model_family"],
                            "parameter_scale": spec["parameter_scale"]}
    try:
        for shard in args.shards:
            items = build_items(tok, args.n_items, shard)
            print(f"[e5] {args.model_key} shard{shard}: {len(items)} items built (3 corruptions each)", flush=True)
            df, overlap_df, n_seen, n_valid_all3 = run_shard(
                model=model, tok=tok, dev=dev, L=L, items=items, max_valid=args.max_valid,
                n_null=args.n_null, n_control=args.n_control, max_cut=args.max_cut, rng=rng,
            )
            df.to_csv(ws / "custom_outputs" / f"{args.tag}_{args.model_key}_shard{shard}_cases.csv", index=False)
            overlap_df.to_csv(ws / "custom_outputs" / f"{args.tag}_{args.model_key}_shard{shard}_overlap.csv", index=False)

            per_method = {}
            for method in METHODS:
                v = df[df[f"{method}_valid"] == True]
                fnd = v[v[f"{method}_cut_found"] == True]
                per_method[method] = {
                    "n_valid": int(len(v)),
                    "cut_found_rate": float(v[f"{method}_cut_found"].mean()) if len(v) else math.nan,
                    "mean_cut_size": float(fnd[f"{method}_cut_size"].mean()) if len(fnd) else math.nan,
                    "mean_null_enlarged": float(fnd[f"{method}_null_enlarged"].mean()) if len(fnd) else math.nan,
                    "mean_null_control_only": float(fnd[f"{method}_null_control_only"].mean()) if len(fnd) else math.nan,
                }
            overlap_summary = {}
            if len(overlap_df):
                for a, b in combinations(METHODS, 2):
                    sub = overlap_df[(overlap_df["method_a"] == a) & (overlap_df["method_b"] == b)]
                    overlap_summary[f"{a}_vs_{b}"] = {
                        "n_pairs": int(len(sub)),
                        "mean_jaccard": float(sub["jaccard"].mean()) if len(sub) else math.nan,
                        "mean_abs_size_diff": float(sub["size_diff"].abs().mean()) if len(sub) else math.nan,
                    }
            s = {"n_seen": n_seen, "n_valid_all3_methods": n_valid_all3,
                "per_method": per_method, "overlap": overlap_summary}
            cell[f"shard{shard}"] = s
            print(f"  [shard{shard}] n_valid_all3={n_valid_all3} per_method={json.dumps(per_method)}", flush=True)
            print(f"  [shard{shard}] overlap={json.dumps(overlap_summary)}", flush=True)
    finally:
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out = ws / "custom_outputs" / f"{args.tag}_{args.model_key}_summary.json"
    out.write_text(json.dumps(cell, indent=2), encoding="utf-8")
    print(f"[e5] wrote {out}")


if __name__ == "__main__":
    main()
