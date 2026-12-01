"""R1 round 2: re-score the integrated-gradients baseline with enough steps to converge.

Round 1 used 32 Riemann steps; IG's completeness check (sum of attributions = change in the
logit difference) was off by a median of 6.5 logits, so the IG row was under-powered. This
re-runs ONLY that baseline, on exactly the round-1 cases (same prompt, same cut size k, same
pool, same layer) and the same held-out counterfactuals (they are generated deterministically),
and records the completeness error relative to the effect size for every case.

Input : $R1_OUT/<in-tag>_<model>_<pack>.jsonl   (round-1 exp1 records)
Output: $R1_OUT/exp1b_<in-tag>_<model>_<pack>.jsonl
"""
from __future__ import annotations

import argparse
import gc
import time

import r1_common as rc
import r1_exp1_baselines_heldout as x1  # sets up sys.path and imports the paper's modules

import custom_experiment as ce  # noqa: E402
import phase2_finer_cut as p2  # noqa: E402
import torch  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--packs", nargs="+", default=["pack_a"])
    ap.add_argument("--in-tag", default="exp1")
    ap.add_argument("--ig-steps", type=int, default=256)
    ap.add_argument("--ig-batch", type=int, default=4)
    args = ap.parse_args()
    out = rc.ensure_out()
    model_id = str(ce.MODEL_SPECS[args.model_key]["model_id"])
    print(f"[exp1b] loading {model_id}", flush=True)
    model, tok = ce.load_model_and_tokenizer(model_id)
    for prm in model.parameters():
        prm.requires_grad_(False)
    lti = ce.resolve_single_token_ids(tok, ce.LABELS)
    rows = {r["prompt_id"]: r for r in ce.jsonl_load(rc.EXP_DIR / "prompts.jsonl")}
    try:
        for pack in args.packs:
            src = out / f"{args.in_tag}_{args.model_key}_{pack}.jsonl"
            recs = [r for r in rc.jsonl_read(src) if r.get("valid") and r.get("cut_found")]
            if not recs:
                print(f"[exp1b] no round-1 records in {src}; skipping", flush=True)
                continue
            dst = out / f"exp1b_{args.in_tag}_{args.model_key}_{pack}.jsonl"
            done = {r["prompt_id"] for r in rc.jsonl_read(dst)}
            print(f"[exp1b] {src.name}: {len(recs)} cases ({len(done)} already done)", flush=True)
            for i, r in enumerate(recs):
                if r["prompt_id"] in done:
                    continue
                t0 = time.time()
                row = rows[r["prompt_id"]]
                li = int(r["layer_idx"])
                lab = f"L{li}"
                correct = str(row["correct_label"])
                b = x1.make_bundle(model, tok, lti, row, li, lab)
                sc = x1.Scorer(model, lti, b, lab, li, correct)
                pool, k, cut, logical = r["pool"], int(r["cut_size"]), r["cut"], r["logical_set"]
                alt = x1.competitor_label(b, correct)
                ig, err, dm = x1.integrated_gradients(model, b.clean_encoded, b.scrubbed_encoded, int(lti[correct]),
                                                      int(lti[alt]), args.ig_steps, args.ig_batch)
                S = x1.top_k({p: abs(float(ig[p])) for p in pool}, k)
                ins = x1.set_record(sc, S, cut, logical)
                held = {}
                for cf_row in rc.fresh_counterfactuals(ce, row, len(r["held_out"]),
                                                       key=f"{r['model_key']}|{row['lexical_pack']}"):
                    try:
                        b2 = x1.make_bundle(model, tok, lti, cf_row, li, lab)
                    except RuntimeError:
                        continue
                    sc2 = x1.Scorer(model, lti, b2, lab, li, correct)
                    rs2, as2, ra2, aa2 = sc2.dual(S)
                    held[str(cf_row["_cf_index"])] = {"pass": p2.qualifies(rs2, as2, ra2, aa2, correct, x1.THR),
                                                      "restore": rs2, "ablate": as2,
                                                      "steer_to_cf_answer": aa2 == cf_row["_cf_answer"]}
                rec = {"prompt_id": r["prompt_id"], "ig_steps": args.ig_steps, "set": S, "in_sample": ins,
                       "held_out": held, "completeness_err": err, "delta_metric": dm,
                       "rel_err": err / max(abs(dm), 1e-6), "seconds": round(time.time() - t0, 1)}
                rc.jsonl_append(dst, rec)
                print(f"  [{i+1:3d}/{len(recs)}] {r['prompt_id']} rel_err={rec['rel_err']:.3f} "
                      f"truth={ins['equals_logical']} pass={ins['pass']} ({rec['seconds']}s)", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
