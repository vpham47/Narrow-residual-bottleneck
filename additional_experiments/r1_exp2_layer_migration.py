"""R1 Experiment 2: how the located positions change across layers.

Records which positions form the cut at each depth and their overlap between depths.

The paper's layer sweep (Table 20) recorded cut size and pass rates per depth but not WHICH
positions were selected. This re-runs the same search at a grid of depths and records them, with
two candidate pools:

  P1 (paper's pool)  : the relevant evidence positions. Gives overlap across depth directly
                       (Jaccard / exact match between depths, against chance).
  P2 (extended pool) : every position from the start of the task block to the final token
                       (evidence lines, distractor lines, question, answer prompt, final token).
                       Lets the search follow the information when it LEAVES the evidence
                       tokens, which is what Table 20's late-layer "no cut" suggests.

Also: the mid-layer P1 cut is re-tested at every depth (does the same set keep working?).
Every cut position is labelled with its role (selector token, selected value token, punctuation
of the same line, question, final position, ...), so the migration can be read off directly.

Search, patching, scoring and qualification are the paper's (phase2_finer_cut) verbatim.
Output: $R1_OUT/exp2_<model>_<pack>.jsonl, one line per case.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from typing import Any, Dict, List

import r1_common as rc

rc.use_main_experiment()

import numpy as np  # noqa: E402
import torch  # noqa: E402

import custom_experiment as ce  # noqa: E402
import phase2_finer_cut as p2  # noqa: E402

THR = 0.8


def capture_multi(model, enc, lti, layer_indices):
    with torch.no_grad():
        out = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                    position_ids=enc.position_ids, output_hidden_states=True,
                    use_cache=False, return_dict=True)
    probs = ce.restricted_probs(out.logits[0, enc.prompt_len - 1].float(), lti, ce.LABELS)
    hid = {li: out.hidden_states[li][0].detach().float().cpu().numpy().astype(np.float32) for li in layer_indices}
    return probs, hid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--packs", nargs="+", default=["pack_a"])
    ap.add_argument("--families", nargs="+", default=rc.SELECTOR_FAMILIES)
    ap.add_argument("--max-examples", type=int, default=60)
    ap.add_argument("--max-valid", type=int, default=20)
    ap.add_argument("--layer-fracs", nargs="+", type=float,
                    default=[0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875])
    ap.add_argument("--p2-max", type=int, default=4, help="max cut size searched in the extended pool")
    ap.add_argument("--skip-p2", action="store_true")
    ap.add_argument("--harm-threshold", type=float, default=0.20)
    ap.add_argument("--tag", default="exp2")
    args = ap.parse_args()

    out_dir = rc.ensure_out()
    model_id = args.model_id or str(ce.MODEL_SPECS[args.model_key]["model_id"])
    print(f"[exp2] loading {model_id}", flush=True)
    model, tok = ce.load_model_and_tokenizer(model_id)
    lti = ce.resolve_single_token_ids(tok, ce.LABELS)
    n = ce.infer_num_layers(model)
    half = ce.resolve_layer_index(n, "half")
    layers = sorted({max(1, min(n - 1, int(round(f * n)))) for f in args.layer_fracs} | {half})
    print(f"[exp2] {n} layers; sweep {layers} (half={half})", flush=True)
    rows_all = ce.jsonl_load(rc.EXP_DIR / "prompts.jsonl")
    try:
        for pack in args.packs:
            path = out_dir / f"{args.tag}_{args.model_key}_{pack}.jsonl"
            done = {r["prompt_id"]: r for r in rc.jsonl_read(path)}
            n_valid = sum(1 for r in done.values() if r.get("valid"))
            rows = [r for r in rows_all if str(r["lexical_pack"]) == pack
                    and str(r["prompt_family"]) in set(args.families)
                    and 1 <= int(r["example_rank"]) <= args.max_examples]
            rows.sort(key=lambda r: (int(r["example_rank"]), str(r["prompt_family"])))
            for row in rows:
                if n_valid >= args.max_valid:
                    break
                if row["prompt_id"] in done:
                    continue
                dev = ce.model_input_device(model)
                ce_ = ce.encode_prompt(tok, dev, ce.render_segments(row, scrubbed=False))
                cf_ = ce.encode_prompt(tok, dev, ce.render_segments(row, scrubbed=True))
                if ce_.prompt_len != cf_.prompt_len or any(
                        len(ce_.group_positions[g]) != len(cf_.group_positions[g]) for g in ce.GROUP_ORDER):
                    rc.jsonl_append(path, {"prompt_id": row["prompt_id"], "valid": False, "reason": "misaligned"})
                    continue
                cp, ch = capture_multi(model, ce_, lti, layers)
                sp, sh = capture_multi(model, cf_, lti, layers)
                correct = str(row["correct_label"])
                c_arg = max(cp.items(), key=lambda kv: (kv[1], kv[0]))[0]
                s_arg = max(sp.items(), key=lambda kv: (kv[1], kv[0]))[0]
                clean_prob, scrub_prob = float(cp[correct]), float(sp[correct])
                harm = clean_prob - scrub_prob
                if not (c_arg == correct and harm >= args.harm_threshold):
                    rc.jsonl_append(path, {"prompt_id": row["prompt_id"], "valid": False, "reason": "inadmissible"})
                    continue
                t0 = time.time()
                rel = json.loads(str(row["relevant_groups_json"]))
                pool1 = sorted({p for g in rel for p in ce_.group_positions[g]})
                all_ev = sorted({p for g in ce.GROUP_ORDER for p in ce_.group_positions[g]})
                pool2 = list(range(min(all_ev), ce_.prompt_len))
                roles = rc.position_roles(row, tok, ce_, cf_)
                logical = rc.logical_set(row, ce_, cf_)
                per_layer: Dict[str, Any] = {}
                bundles = {}
                for li in layers:
                    labl = f"L{li}"
                    b = p2.FinerBundle(row=row, clean_encoded=ce_, scrubbed_encoded=cf_, clean_probs=cp,
                                       scrubbed_probs=sp, clean_argmax=c_arg, scrubbed_argmax=s_arg,
                                       num_layers=n, clean_hidden={labl: ch[li]}, scrubbed_hidden={labl: sh[li]},
                                       relevant_positions=pool1, all_evidence_positions=all_ev)
                    bundles[li] = (b, labl)
                    kw = dict(model=model, label_token_ids=lti, bundle=b, layer_label=labl, layer_idx=li,
                              correct_label=correct, clean_prob=clean_prob, scrub_prob=scrub_prob,
                              harm=harm, thr=THR)
                    c1, r1, a1 = p2.greedy_min_cut(candidate_positions=pool1, **kw)
                    entry = {"layer": li, "frac": round(li / n, 3),
                             "p1_cut": sorted(c1), "p1_found": len(c1) > 0, "p1_restore": r1, "p1_ablate": a1,
                             "p1_roles": [roles.get(p, "?") for p in sorted(c1)],
                             "p1_equals_logical": sorted(c1) == logical}
                    if not args.skip_p2:
                        c2, r2, a2 = p2.greedy_min_cut(candidate_positions=pool2, max_size=args.p2_max, **kw)
                        entry.update({"p2_cut": sorted(c2), "p2_found": len(c2) > 0, "p2_restore": r2,
                                      "p2_ablate": a2, "p2_roles": [roles.get(p, "?") for p in sorted(c2)]})
                    per_layer[str(li)] = entry
                # carry-over: the mid-layer P1 cut re-tested at every depth
                half_cut = per_layer[str(half)]["p1_cut"]
                for li in layers:
                    e = per_layer[str(li)]
                    if half_cut:
                        b, labl = bundles[li]
                        rs, as_, ra, aa = p2.joint_scores_for_positions(
                            model=model, label_token_ids=lti, bundle=b, layer_label=labl, layer_idx=li,
                            positions=half_cut, correct_label=correct, clean_prob=clean_prob,
                            scrub_prob=scrub_prob, harm=harm)
                        e["half_cut_passes_here"] = p2.qualifies(rs, as_, ra, aa, correct, THR)
                        e["half_cut_restore_here"], e["half_cut_ablate_here"] = rs, as_
                    else:
                        e["half_cut_passes_here"] = None
                rec = {"prompt_id": row["prompt_id"], "family": row["prompt_family"], "pack": pack,
                       "valid": True, "harm": harm, "n_layers": n, "half": half, "layers": layers,
                       "pool1_size": len(pool1), "pool2_size": len(pool2), "logical_set": logical,
                       "per_layer": per_layer, "model_key": args.model_key,
                       "seconds": round(time.time() - t0, 1)}
                rc.jsonl_append(path, rec)
                n_valid += 1
                traj = " ".join(f"{per_layer[str(li)]['frac']}:{len(per_layer[str(li)]['p1_cut'])}"
                                + (f"/{len(per_layer[str(li)].get('p2_cut', []))}" if not args.skip_p2 else "")
                                for li in layers)
                print(f"  [{n_valid:3d}] {row['prompt_id']} sizes(P1/P2) {traj} ({rec['seconds']}s)", flush=True)
            print(f"[exp2] {args.model_key}/{pack}: {n_valid} valid -> {path}", flush=True)
    finally:
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
