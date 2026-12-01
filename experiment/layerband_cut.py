"""Layer-band experiment for This project.

Reviewer objection: the cut is found at a single, a-priori-fixed middle layer L, so it shows
where information passes AT that layer, not that a bottleneck exists across network depth.

This experiment answers it directly: run the exact same dual restore-and-sever min-cut search
and permutation null at a BAND of layers (a grid of depth fractions), not just the middle, and
report where a narrow, null-beating cut is found as a function of depth. Reuses phase2_finer_cut
primitives verbatim (same qualification, same greedy search, same null); only the layer index
varies.

Output: custom_outputs/layerband_<model>_<pack>_cases.csv (one row per (case, layer)) +
a summary json with per-layer cut-found / mean-size / narrow / null.
"""
from __future__ import annotations
import argparse, gc, json, math, random, zlib
from pathlib import Path
from typing import Any, Dict, List

import numpy as np, pandas as pd, torch
import custom_experiment as ce
import phase2_finer_cut as p2


def capture_multi_layer_hidden(*, model, encoded, label_token_ids, layer_indices):
    """Full hidden state [seq,d] at each requested absolute layer index."""
    with torch.no_grad():
        out = model(input_ids=encoded.input_ids, attention_mask=encoded.attention_mask,
                    position_ids=encoded.position_ids, output_hidden_states=True,
                    use_cache=False, return_dict=True)
    logits = out.logits[0, encoded.prompt_len - 1].float().detach()
    probs = ce.restricted_probs(logits, label_token_ids, ce.LABELS)
    hidden = {li: out.hidden_states[li][0].detach().float().cpu().numpy().astype(np.float32)
              for li in layer_indices}
    return probs, hidden


def evaluate_case_layerband(*, model, tokenizer, label_token_ids, row, layer_fracs, n_null, rng, thr=0.8):
    """Build one bundle, then run the cut search at each layer index in the band."""
    device = ce.model_input_device(model)
    clean_enc = ce.encode_prompt(tokenizer, device, ce.render_segments(row, scrubbed=False))
    scrub_enc = ce.encode_prompt(tokenizer, device, ce.render_segments(row, scrubbed=True))
    for g in ce.GROUP_ORDER:
        if len(clean_enc.group_positions[g]) != len(scrub_enc.group_positions[g]):
            return []  # tokenization mismatch, skip
    num_layers = ce.infer_num_layers(model)
    layer_indices = sorted({max(1, min(num_layers - 1, int(round(f * num_layers)))) for f in layer_fracs})
    clean_probs, clean_hidden = capture_multi_layer_hidden(
        model=model, encoded=clean_enc, label_token_ids=label_token_ids, layer_indices=layer_indices)
    scrub_probs, scrub_hidden = capture_multi_layer_hidden(
        model=model, encoded=scrub_enc, label_token_ids=label_token_ids, layer_indices=layer_indices)
    correct = str(row["correct_label"])
    clean_prob = float(clean_probs[correct]); scrub_prob = float(scrub_probs[correct])
    harm = clean_prob - scrub_prob
    clean_argmax = max(clean_probs.items(), key=lambda kv: (kv[1], kv[0]))[0]
    valid = bool(clean_argmax == correct and harm >= 0.20)
    if not valid:
        return []
    relevant_groups = json.loads(str(row["relevant_groups_json"]))
    relevant_positions = sorted({p for g in relevant_groups for p in clean_enc.group_positions[g]})
    rows = []
    for li in layer_indices:
        # build a per-layer FinerBundle-like object reusing p2's patching (keyed by a label)
        lab = f"L{li}"
        bundle = p2.FinerBundle(
            row=row, clean_encoded=clean_enc, scrubbed_encoded=scrub_enc,
            clean_probs=clean_probs, scrubbed_probs=scrub_probs,
            clean_argmax=clean_argmax, scrubbed_argmax=max(scrub_probs.items(), key=lambda kv:(kv[1],kv[0]))[0],
            num_layers=num_layers,
            clean_hidden={lab: clean_hidden[li]}, scrubbed_hidden={lab: scrub_hidden[li]},
            relevant_positions=relevant_positions,
            all_evidence_positions=sorted({p for g in ce.GROUP_ORDER for p in clean_enc.group_positions[g]}))
        cut, rs, as_ = p2.greedy_min_cut(
            model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=lab,
            layer_idx=li, candidate_positions=relevant_positions, correct_label=correct,
            clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm, thr=thr)
        found = len(cut) > 0; k = len(cut)
        null_rel = math.nan
        if found:
            null_rel = p2.permutation_null(
                model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=lab,
                layer_idx=li, cut_size=k, pool_positions=relevant_positions, exclude=cut,
                correct_label=correct, clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm,
                n_samples=n_null, rng=rng, thr=thr)
        rows.append(dict(prompt_id=str(row["prompt_id"]), layer_index=li,
                         layer_frac=round(li / num_layers, 3), num_layers=num_layers,
                         harm=harm, cut_found=found, cut_size=(float(k) if found else math.nan),
                         narrow=bool(found and k <= 2), null_relevant=null_rel,
                         restore=float(rs) if found else math.nan, ablate=float(as_) if found else math.nan))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--packs", nargs="+", default=["pack_a"])
    ap.add_argument("--max-examples", type=int, default=60)
    ap.add_argument("--n-null", type=int, default=20)
    ap.add_argument("--max-valid-per-cell", type=int, default=20)
    ap.add_argument("--layer-fracs", nargs="+", type=float,
                    default=[0.25, 0.375, 0.5, 0.625, 0.75, 0.875])
    ap.add_argument("--families", nargs="+", default=None,
                    help="restrict to these prompt families (e.g. OLMo2 can only solve "
                         "mode_pick+route_pick under this prompt format).")
    ap.add_argument("--tag", default="layerband")
    args = ap.parse_args()
    ws = Path(args.workspace).resolve()
    rows_all = ce.jsonl_load(ws / "prompts.jsonl")
    if args.families:
        rows_all = [r for r in rows_all if str(r["prompt_family"]) in set(args.families)]
    ranks = set(range(1, args.max_examples + 1))
    spec = ce.MODEL_SPECS[args.model_key]
    print(f"[layerband] loading {spec['model_id']} ...", flush=True)
    model, tokenizer = ce.load_model_and_tokenizer(str(spec["model_id"]))
    label_token_ids = ce.resolve_single_token_ids(tokenizer, ce.LABELS)
    summaries = {}
    try:
        for pack in args.packs:
            rng = random.Random(zlib.crc32(f"lb|{args.model_key}|{pack}".encode()) & 0xFFFFFFFF)
            rows = [r for r in rows_all if int(r["example_rank"]) in ranks and str(r["lexical_pack"]) == pack]
            recs = []; n_valid = 0
            for i, row in enumerate(rows):
                if n_valid >= args.max_valid_per_cell:
                    break
                case_rows = evaluate_case_layerband(
                    model=model, tokenizer=tokenizer, label_token_ids=label_token_ids, row=row,
                    layer_fracs=args.layer_fracs, n_null=args.n_null, rng=rng)
                if case_rows:
                    n_valid += 1
                    for cr in case_rows:
                        cr.update(model_key=args.model_key, pack=pack)
                    recs.extend(case_rows)
                if (i + 1) % 20 == 0:
                    print(f"    ... {i+1}/{len(rows)} valid={n_valid}", flush=True)
            df = pd.DataFrame(recs)
            df.to_csv(ws / "custom_outputs" / f"{args.tag}_{args.model_key}_{pack}_cases.csv", index=False)
            # per-layer summary
            per_layer = {}
            for lf, g in df.groupby("layer_frac"):
                found = g[g["cut_found"] == True]
                per_layer[str(lf)] = dict(
                    n_cases=int(len(g)),
                    cut_found_rate=round(float(g["cut_found"].mean()), 3),
                    mean_cut_size=round(float(found["cut_size"].mean()), 3) if len(found) else None,
                    narrow_rate=round(float(found["narrow"].mean()), 3) if len(found) else None,
                    mean_null=round(float(found["null_relevant"].mean()), 4) if len(found) else None)
            summaries[pack] = dict(n_valid=n_valid, per_layer=per_layer)
            print(f"    [{pack}] {json.dumps(per_layer)}", flush=True)
    finally:
        del model, tokenizer; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    (ws / "custom_outputs" / f"{args.tag}_{args.model_key}_summary.json").write_text(
        json.dumps(summaries, indent=2))
    print("[layerband] done")


if __name__ == "__main__":
    main()
