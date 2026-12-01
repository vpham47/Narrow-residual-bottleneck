"""This project — Step 4: multi-site audit panel.

For fixed prompts + valid cases, compares the minimal-causal-cut signal across
intervention SITES (norm-aware, via site_adapter.py):
  - block_input_residual         (this method current; norm-invariant)
  - attention_input
  - mlp_write_after_norm          (norm-aware MLP write into the residual)
  - random same-size null         (per site)

Reports per (model, site): cut_found, narrow(<=2) rate, mean cut size, and the
true/null qualify ratio. If OLMo recovers a strong signal ONLY at the norm-aware
write site (and not at block_input_residual), the earlier OLMo negative was an
instrument artifact. If OLMo recovers once restricted to solvable families at the
SAME residual site, it was a capability/family-mix artifact.

Cut search: greedy forward-selection over relevant-group token positions, dual
qualification restore_score>=thr AND ablate_score>=thr (same criterion as Phase 2),
patching the chosen site's OUTPUT (clean->scrub for restore, scrub->clean for ablate).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import zlib
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import torch

import custom_experiment as ce
from site_adapter import SiteHookManager

THR = 0.8
HARM = 0.20


def restricted_logits_to_probs(model, enc, label_token_ids, prompt_len) -> Dict[str, float]:
    logits = enc.logits[0, prompt_len - 1].float().detach()
    return ce.restricted_probs(logits, label_token_ids, ce.LABELS)


def run_clean_capture(model, encoded, label_token_ids, mgr: SiteHookManager, site: str):
    """Return (probs, captured_site_values[seq,d])."""
    holder = {}
    def fwd():
        with torch.no_grad():
            holder["out"] = model(input_ids=encoded.input_ids, attention_mask=encoded.attention_mask,
                                  position_ids=encoded.position_ids, use_cache=False, return_dict=True)
    vals = mgr.capture(model, fwd, site)
    out = holder["out"]
    probs = ce.restricted_probs(out.logits[0, encoded.prompt_len - 1].float().detach(), label_token_ids, ce.LABELS)
    return probs, vals


def run_patched(model, encoded_target, label_token_ids, mgr: SiteHookManager, site: str,
                positions: Sequence[int], source_vals: torch.Tensor) -> Dict[str, float]:
    device = ce.model_input_device(model)
    handles = mgr.make_patch_handles(site, list(positions), source_vals, encoded_target.prompt_len,
                                     device, next(model.parameters()).dtype)
    try:
        with torch.no_grad():
            out = model(input_ids=encoded_target.input_ids, attention_mask=encoded_target.attention_mask,
                        position_ids=encoded_target.position_ids, use_cache=False, return_dict=True)
    finally:
        for h in handles:
            h.remove()
    return ce.restricted_probs(out.logits[0, encoded_target.prompt_len - 1].float().detach(), label_token_ids, ce.LABELS)


def qualifies(rs, as_, ra, aa, correct):
    return bool(pd.notna(rs) and pd.notna(as_) and rs >= THR and as_ >= THR and ra == correct and aa != correct)


def joint_scores(model, label_token_ids, mgr, site, clean_enc, scrub_enc, clean_site, scrub_site,
                 positions, correct, clean_p, scrub_p, harm):
    restored = run_patched(model, scrub_enc, label_token_ids, mgr, site, positions, clean_site)
    ablated = run_patched(model, clean_enc, label_token_ids, mgr, site, positions, scrub_site)
    ra = max(restored.items(), key=lambda kv: (kv[1], kv[0]))[0]
    aa = max(ablated.items(), key=lambda kv: (kv[1], kv[0]))[0]
    rs = ce.normalized_delta(float(restored[correct]) - scrub_p, harm)
    as_ = ce.normalized_delta(clean_p - float(ablated[correct]), harm)
    return rs, as_, ra, aa


def greedy_cut(model, label_token_ids, mgr, site, clean_enc, scrub_enc, clean_site, scrub_site,
               cand_positions, correct, clean_p, scrub_p, harm, max_size=4):
    chosen, remaining = [], list(cand_positions)
    while remaining and len(chosen) < max_size:
        best_pos, best_min, best = None, -math.inf, None
        for pos in remaining:
            trial = chosen + [pos]
            rs, as_, ra, aa = joint_scores(model, label_token_ids, mgr, site, clean_enc, scrub_enc,
                                           clean_site, scrub_site, trial, correct, clean_p, scrub_p, harm)
            m = min(rs if pd.notna(rs) else -9, as_ if pd.notna(as_) else -9)
            if m > best_min:
                best_min, best_pos, best = m, pos, (rs, as_, ra, aa)
        chosen.append(best_pos); remaining.remove(best_pos)
        if qualifies(*best, correct):
            return chosen
    return []


def null_rate(model, label_token_ids, mgr, site, clean_enc, scrub_enc, clean_site, scrub_site,
              k, pool, correct, clean_p, scrub_p, harm, n, rng):
    if k == 0 or len(pool) < k:
        return math.nan
    q = 0
    for _ in range(n):
        samp = rng.sample(pool, k)
        rs, as_, ra, aa = joint_scores(model, label_token_ids, mgr, site, clean_enc, scrub_enc,
                                       clean_site, scrub_site, samp, correct, clean_p, scrub_p, harm)
        if qualifies(rs, as_, ra, aa, correct):
            q += 1
    return q / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--pack", default="pack_a")
    ap.add_argument("--families", nargs="+", default=None, help="restrict to these prompt families")
    ap.add_argument("--sites", nargs="+",
                    default=["block_input_residual", "attention_input", "mlp_write_after_norm"])
    ap.add_argument("--max-examples", type=int, default=40)
    ap.add_argument("--max-valid", type=int, default=24)
    ap.add_argument("--n-null", type=int, default=8)
    ap.add_argument("--tag", default="siteaudit")
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    rows_all = ce.jsonl_load(ws / "prompts.jsonl")
    ranks = set(range(1, args.max_examples + 1))
    rows = [r for r in rows_all if int(r["example_rank"]) in ranks and str(r["lexical_pack"]) == args.pack]
    if args.families:
        rows = [r for r in rows if str(r["prompt_family"]) in set(args.families)]

    spec = ce.MODEL_SPECS[args.model_key]
    print(f"[siteaudit] loading {spec['model_id']} ...", flush=True)
    model, tokenizer = ce.load_model_and_tokenizer(str(spec["model_id"]))
    label_token_ids = ce.resolve_single_token_ids(tokenizer, ce.LABELS)
    base = model.model if hasattr(model, "model") else model
    L = len(base.layers) // 2
    mgr = SiteHookManager(base.layers[L], getattr(model.config, "model_type", ""))
    avail = {s: mgr.sites[s].available for s in args.sites if s in mgr.sites}
    print(f"[siteaudit] block L={L} sites available: {avail}", flush=True)
    rng = random.Random(zlib.crc32(f"{args.model_key}|{args.pack}".encode()) & 0xFFFFFFFF)

    records: List[Dict[str, Any]] = []
    n_valid = 0
    try:
        for row in rows:
            if n_valid >= args.max_valid:
                break
            correct = str(row["correct_label"])
            device = ce.model_input_device(model)
            clean_enc = ce.encode_prompt(tokenizer, device, ce.render_segments(row, scrubbed=False))
            scrub_enc = ce.encode_prompt(tokenizer, device, ce.render_segments(row, scrubbed=True))
            # validity precheck via clean/scrub argmax+harm at the output
            with torch.no_grad():
                co = model(input_ids=clean_enc.input_ids, attention_mask=clean_enc.attention_mask,
                           position_ids=clean_enc.position_ids, use_cache=False, return_dict=True)
                so = model(input_ids=scrub_enc.input_ids, attention_mask=scrub_enc.attention_mask,
                           position_ids=scrub_enc.position_ids, use_cache=False, return_dict=True)
            cp = ce.restricted_probs(co.logits[0, clean_enc.prompt_len-1].float(), label_token_ids, ce.LABELS)
            sp = ce.restricted_probs(so.logits[0, scrub_enc.prompt_len-1].float(), label_token_ids, ce.LABELS)
            clean_arg = max(cp.items(), key=lambda kv:(kv[1],kv[0]))[0]
            clean_p, scrub_p = float(cp[correct]), float(sp[correct])
            harm = clean_p - scrub_p
            if not (clean_arg == correct and harm >= HARM):
                continue
            n_valid += 1
            rel_positions = sorted({p for g in json.loads(str(row["relevant_groups_json"]))
                                    for p in clean_enc.group_positions[g]})
            rec = {"prompt_id": row["prompt_id"], "prompt_family": row["prompt_family"], "harm": harm}
            for site in args.sites:
                if site not in mgr.sites or not mgr.sites[site].available:
                    rec[f"{site}__cut_size"] = math.nan
                    continue
                clean_site = mgr.capture(model, lambda: model(input_ids=clean_enc.input_ids,
                    attention_mask=clean_enc.attention_mask, position_ids=clean_enc.position_ids,
                    use_cache=False, return_dict=True), site)
                scrub_site = mgr.capture(model, lambda: model(input_ids=scrub_enc.input_ids,
                    attention_mask=scrub_enc.attention_mask, position_ids=scrub_enc.position_ids,
                    use_cache=False, return_dict=True), site)
                cut = greedy_cut(model, label_token_ids, mgr, site, clean_enc, scrub_enc, clean_site,
                                 scrub_site, rel_positions, correct, clean_p, scrub_p, harm)
                found = len(cut) > 0
                nr = null_rate(model, label_token_ids, mgr, site, clean_enc, scrub_enc, clean_site,
                               scrub_site, len(cut), rel_positions, correct, clean_p, scrub_p, harm,
                               args.n_null, rng) if found else math.nan
                rec[f"{site}__cut_found"] = found
                rec[f"{site}__cut_size"] = float(len(cut)) if found else math.nan
                rec[f"{site}__narrow"] = bool(found and len(cut) <= 2)
                rec[f"{site}__null"] = nr
            records.append(rec)
            if n_valid % 8 == 0:
                print(f"    ... valid={n_valid}", flush=True)
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(records)
    fam_tag = "+".join(args.families) if args.families else "all"
    out_csv = ws / "custom_outputs" / f"{args.tag}_{args.model_key}_{args.pack}_{fam_tag}.csv"
    df.to_csv(out_csv, index=False)
    summ = {"model_key": args.model_key, "pack": args.pack, "families": fam_tag, "n_valid": int(len(df))}
    print(f"\n=== SITE AUDIT {args.model_key} / {args.pack} / {fam_tag} (n_valid={len(df)}) ===")
    for site in args.sites:
        if f"{site}__cut_size" not in df.columns:
            print(f"  {site:30s}: unavailable"); continue
        cf = df[f"{site}__cut_found"].mean() if f"{site}__cut_found" in df else math.nan
        nm = df[f"{site}__narrow"].mean() if f"{site}__narrow" in df else math.nan
        sz = df[f"{site}__cut_size"].mean()
        nl = df[f"{site}__null"].mean()
        ratio = (cf / nl) if (nl and nl > 0) else float("inf")
        summ[site] = {"cut_found": float(cf), "narrow": float(nm), "mean_size": float(sz),
                      "null": float(nl), "true_null_ratio": (None if ratio==float('inf') else float(ratio))}
        print(f"  {site:30s}: cut_found={cf:.2f} narrow={nm:.2f} mean_size={sz:.2f} null={nl:.3f} "
              f"ratio={'inf' if ratio==float('inf') else f'{ratio:.0f}x'}")
    (ws / "custom_outputs" / f"{args.tag}_{args.model_key}_{args.pack}_{fam_tag}_summary.json").write_text(
        json.dumps(summ, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
