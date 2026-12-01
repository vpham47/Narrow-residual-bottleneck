"""R2 Experiment 1: is the cut a REQUIRED pathway, or a site whose intervention
OVERRIDES information that is still available elsewhere?

The paper's ablation writes the corrupted run's state into the cut. That state carries the
competing answer, so a flip could in principle come from the injected state outvoting clean
information that still reaches the answer through other positions. This experiment removes the
information at the cut WITHOUT injecting any competing answer:

  neutral mean   For each case, build M fillings of the relevant lines (selector + both branch
                 values). They are exactly balanced over the two selector states and over all six
                 answer labels, the clean answer included (each answer appears M/6 times). The
                 layer-L state at the cut is replaced, in the CLEAN run, by the mean of the cut's
                 state over these fillings. That mean has no preferred answer.
                   - override hypothesis : the clean information is still available elsewhere and
                     nothing points against it, so the clean answer should SURVIVE;
                   - required pathway    : the clean answer should COLLAPSE.

Controls (same patch, same layer, same clean run):
  same-answer mean      the mean over M fillings that ALL give the clean answer (selector states
                        balanced, the cut's content still varies). If averaging states per se broke
                        the model, this would also flip the answer. It should not.
  other varying sets    every other same-size set of pool positions whose token actually varies
                        across the fillings (for example the competing branch's value), patched
                        with the neutral mean. Positions whose token never varies are excluded:
                        the mean there equals the clean state, so patching them is a no-op (the
                        same issue as the earlier pre-span null).
  complement            all varying pool positions except the cut, neutral mean, jointly.
  scrub (paper)         the paper's own ablation at the cut, recomputed, for reference.

Cuts come from the held-out run (paper's layer, same prompts): $R1_OUT/exp1_<model>_<pack>.jsonl
Output: $R2_OUT/r2exp1_<model>_<pack>.jsonl (one line per case, resumable)
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import time
from typing import Any, Dict, List, Sequence

import r2_common as r2
from r2_common import rc
import r1_exp1_baselines_heldout as x1  # sets sys.path for the paper's modules

import numpy as np  # noqa: E402
import torch  # noqa: E402

import custom_experiment as ce  # noqa: E402
import phase2_finer_cut as p2  # noqa: E402

THR = 0.8


def make_fillings(row: Dict[str, Any], m: int, same_answer: bool, key: str) -> List[Dict[str, Any]]:
    """Rows whose 'scrubbed' rendering is a filling of the relevant lines.
    neutral (same_answer=False): selector state i%2, answer LABELS[(i//2) % 6]  -> exactly balanced.
    same_answer=True           : selector state i%2, answer = clean answer.
    The non-selected branch gets a random label different from the answer (paper invariant)."""
    fam = str(row["prompt_family"])
    sel = rc.SELECTOR_GROUP[fam]
    a, b = rc.BRANCHES[fam]
    rel = json.loads(str(row["relevant_groups_json"]))
    if not {sel, a, b} <= set(rel):
        return []
    opts = r2.SELECTOR_VALUES[fam]
    clean_y = str(row["correct_label"])
    rng = rc.stable_rng(f"r2mean|{key}|{row['prompt_id']}|{int(same_answer)}")
    out = []
    for i in range(m):
        sv = {g: str(row[g]) for g in rel}
        sv[sel] = opts[i % 2]
        chosen = rc.selected_branch(row, scrubbed_values={sel: sv[sel]})
        other = b if chosen == a else a
        y = clean_y if same_answer else ce.LABELS[(i // 2) % len(ce.LABELS)]
        sv[chosen] = y
        sv[other] = rng.choice([l for l in ce.LABELS if l != y])
        view = dict(row)
        view.update(sv)
        if ce.compute_target_label(view) != y:
            raise RuntimeError(f"filling logic error for {row['prompt_id']}")
        r = dict(row)
        r["scrub_values_json"] = json.dumps(sv, sort_keys=True)
        r["_answer"] = y
        out.append(r)
    return out


def capture_layer_states(model, tok, clean_enc, rows: Sequence[Dict[str, Any]], layer_idx: int, batch: int):
    """Layer-L residual of each filling's prompt; drops fillings whose tokenization does not align
    with the clean prompt. Returns (states [n, T, d] float32, input_ids [n, T], used answers)."""
    device = ce.model_input_device(model)
    encs, answers = [], []
    for r in rows:
        e = ce.encode_prompt(tok, device, ce.render_segments(r, scrubbed=True))
        if e.prompt_len != clean_enc.prompt_len or any(
                e.group_positions.get(g, []) != clean_enc.group_positions.get(g, []) for g in ce.GROUP_ORDER):
            continue
        encs.append(e)
        answers.append(r["_answer"])
    states, ids = [], []
    for i in range(0, len(encs), batch):
        chunk = encs[i:i + batch]
        iid = torch.cat([e.input_ids for e in chunk], 0)
        am = torch.cat([e.attention_mask for e in chunk], 0)
        pid = torch.cat([e.position_ids for e in chunk], 0)
        with torch.no_grad():
            out = model(input_ids=iid, attention_mask=am, position_ids=pid, output_hidden_states=True,
                        use_cache=False, return_dict=True)
        states.append(out.hidden_states[layer_idx].detach().float().cpu().numpy().astype(np.float32))
        ids.append(iid.detach().cpu().numpy())
        del out
    if not states:
        return None, None, []
    return np.concatenate(states, 0), np.concatenate(ids, 0), answers


def patch_eval(model, lti, bundle, layer_idx, positions: Sequence[int], source_full: np.ndarray,
               correct: str, clean_p: float, harm: float, scrub_answer: str) -> Dict[str, Any]:
    pr = p2.patch_positions_probs(model=model, encoded_target=bundle.clean_encoded, label_token_ids=lti,
                                  layer_idx=layer_idx, positions=list(positions), source_hidden_full=source_full)
    arg = max(pr.items(), key=lambda kv: (kv[1], kv[0]))[0]
    pc = float(pr[correct])
    ent = -sum(v * math.log(v) for v in pr.values() if v > 0)
    return {"positions": sorted(int(p) for p in positions), "p_correct": pc, "argmax": arg,
            "flipped": arg != correct, "drop": ce.normalized_delta(clean_p - pc, harm),
            "removal_pass": bool(arg != correct and ce.normalized_delta(clean_p - pc, harm) >= THR),
            "p_max": max(pr.values()), "entropy": ent, "argmax_is_scrub_answer": arg == scrub_answer}


def run_case(args, model, tok, lti, row, r1rec) -> Dict[str, Any]:
    li = int(r1rec["layer_idx"])
    lab = f"L{li}"
    correct = str(row["correct_label"])
    b = x1.make_bundle(model, tok, lti, row, li, lab)
    clean_p = float(b.clean_probs[correct])
    scrub_p = float(b.scrubbed_probs[correct])
    harm = clean_p - scrub_p
    cut = [int(p) for p in r1rec["cut"]]
    pool = [int(p) for p in r1rec["pool"]]
    k = len(cut)
    key = f"{r1rec['model_key']}|{row['lexical_pack']}"
    h_clean = b.clean_hidden[lab]
    rec: Dict[str, Any] = {"prompt_id": row["prompt_id"], "family": row["prompt_family"], "layer_idx": li,
                           "correct": correct, "harm": harm, "clean_p": clean_p, "cut": cut, "cut_size": k,
                           "pool_size": len(pool), "cut_equals_logical": r1rec.get("cut_equals_logical")}
    # paper's ablation, recomputed: must reproduce the round-1 cut
    rs, as_, ra, aa = p2.joint_scores_for_positions(
        model=model, label_token_ids=lti, bundle=b, layer_label=lab, layer_idx=li, positions=cut,
        correct_label=correct, clean_prob=clean_p, scrub_prob=scrub_p, harm=harm)
    rec["cut_still_passes_dual"] = p2.qualifies(rs, as_, ra, aa, correct, THR)
    rec["scrub"] = patch_eval(model, lti, b, li, cut, b.scrubbed_hidden[lab], correct, clean_p, harm, b.scrubbed_argmax)

    st_n, ids_n, ans_n = capture_layer_states(model, tok, b.clean_encoded,
                                              make_fillings(row, args.m, False, key), li, args.batch)
    st_s, ids_s, ans_s = capture_layer_states(model, tok, b.clean_encoded,
                                              make_fillings(row, args.m, True, key), li, args.batch)
    if st_n is None or st_s is None:
        rec["status"] = "no_aligned_fillings"
        return rec
    rec["status"] = "ok"
    rec["n_fillings_neutral"] = len(ans_n)
    rec["n_fillings_same"] = len(ans_s)
    rec["neutral_clean_answer_share"] = sum(1 for y in ans_n if y == correct) / len(ans_n)
    rec["neutral_answer_counts"] = {y: ans_n.count(y) for y in ce.LABELS}
    mean_n = st_n.mean(0).astype(np.float32)  # [T, d]; only the patched rows are used
    mean_s = st_s.mean(0).astype(np.float32)
    # distance of the mean from the clean state at the cut (shows the patch is not a no-op)
    rec["cut_mean_shift_norm_neutral"] = float(np.linalg.norm(mean_n[cut] - h_clean[cut], axis=-1).mean())
    rec["cut_mean_shift_norm_same"] = float(np.linalg.norm(mean_s[cut] - h_clean[cut], axis=-1).mean())
    rec["cut_scrub_shift_norm"] = float(np.linalg.norm(b.scrubbed_hidden[lab][cut] - h_clean[cut], axis=-1).mean())

    rec["mean_neutral"] = patch_eval(model, lti, b, li, cut, mean_n, correct, clean_p, harm, b.scrubbed_argmax)
    rec["mean_same_answer"] = patch_eval(model, lti, b, li, cut, mean_s, correct, clean_p, harm, b.scrubbed_argmax)

    clean_ids = b.clean_encoded.input_ids[0].detach().cpu().numpy()
    varying = sorted(int(p) for p in pool if (ids_n[:, p] != clean_ids[p]).any())
    rec["varying_pool_positions"] = varying
    rec["cut_in_varying"] = all(p in varying for p in cut)
    others = [list(s) for s in itertools.combinations(varying, k) if sorted(s) != sorted(cut)]
    if len(others) > args.max_other_sets:
        rng = rc.stable_rng(f"r2other|{key}|{row['prompt_id']}")
        others = rng.sample(others, args.max_other_sets)
    rec["other_sets"] = [patch_eval(model, lti, b, li, S, mean_n, correct, clean_p, harm, b.scrubbed_argmax)
                         for S in others]
    comp = [p for p in varying if p not in cut]
    rec["complement"] = (patch_eval(model, lti, b, li, comp, mean_n, correct, clean_p, harm, b.scrubbed_argmax)
                         if comp else None)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--packs", nargs="+", default=["pack_a"])
    ap.add_argument("--in-tag", default="exp1", help="held-out-run exp1 tag providing the cuts")
    ap.add_argument("--m", type=int, default=24, help="fillings per mean (multiple of 12 keeps exact balance)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-other-sets", type=int, default=20)
    ap.add_argument("--tag", default="r2exp1")
    args = ap.parse_args()
    out = r2.ensure_out()
    model_id = str(ce.MODEL_SPECS[args.model_key]["model_id"])
    print(f"[r2exp1] loading {model_id}", flush=True)
    model, tok = ce.load_model_and_tokenizer(model_id)
    lti = ce.resolve_single_token_ids(tok, ce.LABELS)
    rows = {r["prompt_id"]: r for r in ce.jsonl_load(rc.EXP_DIR / "prompts.jsonl")}
    try:
        for pack in args.packs:
            src = r2.R1_OUT / f"{args.in_tag}_{args.model_key}_{pack}.jsonl"
            r1recs = [r for r in rc.jsonl_read(src) if r.get("valid") and r.get("cut_found")]
            if not r1recs:
                print(f"[r2exp1] no held-out-run cuts in {src}; skipping", flush=True)
                continue
            dst = out / f"{args.tag}_{args.model_key}_{pack}.jsonl"
            done = {r["prompt_id"] for r in rc.jsonl_read(dst)}
            print(f"[r2exp1] {src.name}: {len(r1recs)} cases ({len(done)} done)", flush=True)
            for i, r1rec in enumerate(r1recs):
                if r1rec["prompt_id"] in done:
                    continue
                t0 = time.time()
                try:
                    rec = run_case(args, model, tok, lti, rows[r1rec["prompt_id"]], r1rec)
                except RuntimeError as exc:
                    rec = {"prompt_id": r1rec["prompt_id"], "status": "error", "error": repr(exc)[:300]}
                rec.update(model_key=args.model_key, pack=pack, seconds=round(time.time() - t0, 1))
                rc.jsonl_append(dst, rec)
                if rec.get("status") == "ok":
                    print(f"  [{i+1:3d}/{len(r1recs)}] {rec['prompt_id']} k={rec['cut_size']} "
                          f"scrub_flip={rec['scrub']['flipped']} neutral_flip={rec['mean_neutral']['flipped']} "
                          f"(drop {rec['mean_neutral']['drop']:.2f}) same_flip={rec['mean_same_answer']['flipped']} "
                          f"others={sum(o['flipped'] for o in rec['other_sets'])}/{len(rec['other_sets'])} "
                          f"({rec['seconds']}s)", flush=True)
                else:
                    print(f"  [{i+1:3d}/{len(r1recs)}] {rec['prompt_id']} status={rec.get('status')}", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
