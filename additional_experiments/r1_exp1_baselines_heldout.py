"""R1 Experiment 1: the cut versus causally identified and attribution-selected sets, scored on
criteria that are NOT the selection test.

Compares the cut with other causally identified and attribution-selected sets, and scores every
set on criteria that are not the selection test.

For every admissible controlled-benchmark case (same prompts, same layer, same pool, same
patching as the paper) we:

  1. locate the dual cut C with the paper's greedy search on the selection counterfactual A;
  2. build size-matched (|S| = |C|) sets from the SAME candidate pool with ten alternative
     selection rules:
        causal, per position     act_patch_min / act_patch_restore / act_patch_ablate
                                 (single-position activation patching, the paper's position
                                  importance, plus its one-sided halves)
        causal, set search       greedy_restore_only (sufficiency-only search, causal-tracing
                                  style) / greedy_ablate_only (necessity-only search)
        gradient approximations  atp_noising / atp_denoising (attribution patching at layer L)
        input attribution        ig_counterfactual (integrated gradients, counterfactual
                                  baseline) / grad_x_input / token_swap_loo (leave-one-out with
                                  the counterfactual token)
     plus a size-matched random set (the paper's null) and the task's ground-truth set;
  3. score every set on three criteria, two of which the search never sees:
        (a) GROUND-TRUTH RECOVERY: does S equal the set the task's rule implies (selector token
            + value token of the selected branch)? External to the dual test.
        (b) HELD-OUT COUNTERFACTUALS: dual test on N fresh counterfactuals of the same item
            (independently drawn replacement values), none used for selection.
        (c) TARGETED STEERING on held-out counterfactuals: after patching S from the
            counterfactual run into the clean run, does the model output the counterfactual's
            specific answer (not merely "breaks")?
     and, for reference, (d) the in-sample dual test on A.

Output: one JSON line per case in $R1_OUT/exp1_<model>_<pack>.jsonl (resumable).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import r1_common as rc

rc.use_main_experiment()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import custom_experiment as ce  # noqa: E402
import phase2_finer_cut as p2  # noqa: E402

THR = 0.8
METHODS = [
    "act_patch_min", "act_patch_restore", "act_patch_ablate",
    "greedy_restore_only", "greedy_ablate_only",
    "atp_noising", "atp_denoising",
    "ig_counterfactual", "grad_x_input", "token_swap_loo",
]
REF_TAGS = ["phase2", "phase3", "phase2ext", "newfam", "gemladder"]


# ----------------------------------------------------------------------------- bundles

def make_bundle(model, tok, lti, row, layer_idx: int, lab: str) -> p2.FinerBundle:
    """Same as p2.build_finer_bundle, but at an explicit layer index (so depths other than the
    named labels can be used). At layer_idx = floor(n/2) it is identical to the paper's bundle."""
    device = ce.model_input_device(model)
    ce_ = ce.encode_prompt(tok, device, ce.render_segments(row, scrubbed=False))
    cf_ = ce.encode_prompt(tok, device, ce.render_segments(row, scrubbed=True))
    if ce_.prompt_len != cf_.prompt_len or any(
            len(ce_.group_positions[g]) != len(cf_.group_positions[g]) for g in ce.GROUP_ORDER):
        raise RuntimeError(f"Group tokenization mismatch prompt_id={row['prompt_id']}")

    def cap(enc):
        with torch.no_grad():
            out = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                        position_ids=enc.position_ids, output_hidden_states=True,
                        use_cache=False, return_dict=True)
        pr = ce.restricted_probs(out.logits[0, enc.prompt_len - 1].float().detach(), lti, ce.LABELS)
        return pr, {lab: out.hidden_states[layer_idx][0].detach().float().cpu().numpy().astype(np.float32)}

    cp, ch = cap(ce_)
    sp, sh = cap(cf_)
    rel = json.loads(str(row["relevant_groups_json"]))
    return p2.FinerBundle(
        row=row, clean_encoded=ce_, scrubbed_encoded=cf_, clean_probs=cp, scrubbed_probs=sp,
        clean_argmax=max(cp.items(), key=lambda kv: (kv[1], kv[0]))[0],
        scrubbed_argmax=max(sp.items(), key=lambda kv: (kv[1], kv[0]))[0],
        num_layers=ce.infer_num_layers(model), clean_hidden=ch, scrubbed_hidden=sh,
        relevant_positions=sorted({p for g in rel for p in ce_.group_positions[g]}),
        all_evidence_positions=sorted({p for g in ce.GROUP_ORDER for p in ce_.group_positions[g]}))


def competitor_label(bundle: p2.FinerBundle, correct: str) -> str:
    if bundle.scrubbed_argmax != correct:
        return bundle.scrubbed_argmax
    return max(((l, v) for l, v in bundle.scrubbed_probs.items() if l != correct), key=lambda kv: kv[1])[0]


# ----------------------------------------------------------------------------- scoring

class Scorer:
    """Dual-test scorer for one (clean, counterfactual) pair, with a cache. Uses the paper's
    joint_scores_for_positions / qualifies verbatim."""

    def __init__(self, model, lti, bundle: p2.FinerBundle, lab: str, layer_idx: int, correct: str):
        self.model, self.lti, self.b, self.lab, self.li, self.correct = model, lti, bundle, lab, layer_idx, correct
        self.clean_prob = float(bundle.clean_probs[correct])
        self.scrub_prob = float(bundle.scrubbed_probs[correct])
        self.harm = self.clean_prob - self.scrub_prob
        self._dual: Dict[Tuple[int, ...], Tuple[float, float, str, str]] = {}
        self._res: Dict[Tuple[int, ...], float] = {}
        self._abl: Dict[Tuple[int, ...], float] = {}

    def dual(self, S: Sequence[int]):
        key = tuple(sorted(int(p) for p in S))
        if key not in self._dual:
            self._dual[key] = p2.joint_scores_for_positions(
                model=self.model, label_token_ids=self.lti, bundle=self.b, layer_label=self.lab,
                layer_idx=self.li, positions=list(key), correct_label=self.correct,
                clean_prob=self.clean_prob, scrub_prob=self.scrub_prob, harm=self.harm)
        return self._dual[key]

    def passes(self, S) -> bool:
        rs, as_, ra, aa = self.dual(S)
        return p2.qualifies(rs, as_, ra, aa, self.correct, THR)

    def restore_only(self, S) -> float:
        key = tuple(sorted(int(p) for p in S))
        if key not in self._res:
            pr = p2.patch_positions_probs(
                model=self.model, encoded_target=self.b.scrubbed_encoded, label_token_ids=self.lti,
                layer_idx=self.li, positions=list(key), source_hidden_full=self.b.clean_hidden[self.lab])
            self._res[key] = ce.normalized_delta(float(pr[self.correct]) - self.scrub_prob, self.harm)
        return self._res[key]

    def ablate_only(self, S) -> float:
        key = tuple(sorted(int(p) for p in S))
        if key not in self._abl:
            pr = p2.patch_positions_probs(
                model=self.model, encoded_target=self.b.clean_encoded, label_token_ids=self.lti,
                layer_idx=self.li, positions=list(key), source_hidden_full=self.b.scrubbed_hidden[self.lab])
            self._abl[key] = ce.normalized_delta(self.clean_prob - float(pr[self.correct]), self.harm)
        return self._abl[key]


def _f(x) -> float:
    return -1e9 if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def top_k(scores: Dict[int, float], k: int) -> List[int]:
    return [p for p, _ in sorted(scores.items(), key=lambda kv: (-_f(kv[1]), kv[0]))[:k]]


def greedy_order(score_fn, pool: Sequence[int], k: int) -> List[int]:
    chosen: List[int] = []
    remaining = list(pool)
    while remaining and len(chosen) < k:
        best, bv = None, -math.inf
        for p in remaining:
            v = _f(score_fn(chosen + [p]))
            if v > bv:
                bv, best = v, p
        chosen.append(best)
        remaining.remove(best)
    return chosen


# ----------------------------------------------------------------------------- gradients

def _embed(model, ids):
    return model.get_input_embeddings()(ids)


def _fwd_embeds(model, x, enc, want_hidden=False):
    B = int(x.shape[0])
    return model(inputs_embeds=x, attention_mask=enc.attention_mask.expand(B, -1),
                 position_ids=enc.position_ids.expand(B, -1), output_hidden_states=want_hidden,
                 use_cache=False, return_dict=True)


def embeds_path_ok(model, enc, lti, ref_probs: Dict[str, float]) -> float:
    """Max |restricted prob| difference between the inputs_embeds path and the input_ids path."""
    with torch.no_grad():
        out = _fwd_embeds(model, _embed(model, enc.input_ids), enc)
    pr = ce.restricted_probs(out.logits[0, enc.prompt_len - 1].float(), lti, ce.LABELS)
    return max(abs(pr[k] - ref_probs[k]) for k in ref_probs)


def atp_estimate(model, enc, layer_idx, tgt_id, alt_id, h_self: np.ndarray, h_other: np.ndarray) -> np.ndarray:
    """Attribution patching: first-order estimate of the change in the logit difference
    (tgt - alt) when the layer-L residual at each position is replaced by the other run's."""
    x = _embed(model, enc.input_ids).detach().requires_grad_(True)
    with torch.enable_grad():
        out = _fwd_embeds(model, x, enc, want_hidden=True)
        h = out.hidden_states[layer_idx]
        h.retain_grad()
        lg = out.logits[0, enc.prompt_len - 1].float()
        (lg[tgt_id] - lg[alt_id]).backward()
    if h.grad is None:
        raise RuntimeError("no gradient reached hidden_states[layer_idx]")
    g = h.grad[0].detach().float().cpu().numpy()
    del out, h, x
    return (g * (h_other - h_self)).sum(-1)


def integrated_gradients(model, enc_clean, enc_cf, tgt_id, alt_id, steps: int, batch: int) -> Tuple[np.ndarray, float, float]:
    """IG on input embeddings with the counterfactual prompt as baseline. Returns per-token
    attribution to the logit difference and the completeness error |sum(attr) - delta_metric|."""
    dtype = model.get_input_embeddings().weight.dtype
    e_c = _embed(model, enc_clean.input_ids).detach().float()
    e_s = _embed(model, enc_cf.input_ids).detach().float()
    diff = e_c - e_s
    total = torch.zeros_like(e_c[0])
    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps
    for i in range(0, steps, batch):
        a = alphas[i:i + batch].to(e_c.device).view(-1, 1, 1)
        x = (e_s + a * diff).to(dtype).detach().requires_grad_(True)
        with torch.enable_grad():
            out = _fwd_embeds(model, x, enc_clean)
            lg = out.logits[:, enc_clean.prompt_len - 1].float()
            (lg[:, tgt_id] - lg[:, alt_id]).sum().backward()
        total += x.grad.detach().float().sum(0)
        del out, x
    attr = (diff[0] * (total / steps)).sum(-1).cpu().numpy()
    with torch.no_grad():
        mc = _fwd_embeds(model, e_c.to(dtype), enc_clean).logits[0, enc_clean.prompt_len - 1].float()
        ms = _fwd_embeds(model, e_s.to(dtype), enc_clean).logits[0, enc_clean.prompt_len - 1].float()
    dm = float((mc[tgt_id] - mc[alt_id]) - (ms[tgt_id] - ms[alt_id]))
    return attr, abs(float(attr.sum()) - dm), dm


def grad_x_input(model, enc, tgt_id, alt_id) -> np.ndarray:
    x = _embed(model, enc.input_ids).detach().requires_grad_(True)
    with torch.enable_grad():
        out = _fwd_embeds(model, x, enc)
        lg = out.logits[0, enc.prompt_len - 1].float()
        (lg[tgt_id] - lg[alt_id]).backward()
    v = (x.grad.detach().float() * x.detach().float()).sum(-1)[0].cpu().numpy()
    del out, x
    return np.abs(v)


def token_swap_loo(model, lti, enc_clean, enc_cf, pool, correct, clean_prob) -> Dict[int, float]:
    """Leave-one-out at the input: swap ONE token for its counterfactual token and measure the
    drop in p(correct). Positions whose token is unchanged in the counterfactual score 0."""
    out: Dict[int, float] = {}
    for p in pool:
        if int(enc_clean.input_ids[0, p]) == int(enc_cf.input_ids[0, p]):
            out[p] = 0.0
            continue
        ids = enc_clean.input_ids.clone()
        ids[0, p] = enc_cf.input_ids[0, p]
        with torch.no_grad():
            o = model(input_ids=ids, attention_mask=enc_clean.attention_mask,
                      position_ids=enc_clean.position_ids, use_cache=False, return_dict=True)
        pr = ce.restricted_probs(o.logits[0, enc_clean.prompt_len - 1].float(), lti, ce.LABELS)
        out[p] = clean_prob - float(pr[correct])
    return out


# ----------------------------------------------------------------------------- per case

def set_record(sc: Scorer, S: Sequence[int], cut: Sequence[int], logical: Sequence[int]) -> Dict[str, Any]:
    rs, as_, ra, aa = sc.dual(S)
    ok = p2.qualifies(rs, as_, ra, aa, sc.correct, THR)
    suff = bool(pd.notna(rs) and rs >= THR and ra == sc.correct)
    nec = bool(pd.notna(as_) and as_ >= THR and aa != sc.correct)
    return {"set": sorted(int(p) for p in S), "size": len(S), "restore": rs, "ablate": as_,
            "pass": ok, "sufficient": suff, "necessary": nec,
            "equals_cut": sorted(S) == sorted(cut), "equals_logical": sorted(S) == sorted(logical),
            "jaccard_logical": rc.jaccard(S, logical)}


def run_case(args, model, tok, lti, row, bundle, lab, layer_idx, ref_cut, rng) -> Dict[str, Any]:
    correct = str(row["correct_label"])
    sc = Scorer(model, lti, bundle, lab, layer_idx, correct)
    pool = list(bundle.relevant_positions)
    ce_, cf_ = bundle.clean_encoded, bundle.scrubbed_encoded
    logical = rc.logical_set(row, ce_, cf_)
    roles = rc.position_roles(row, tok, ce_, cf_)
    t0 = time.time()
    cut, rs, as_ = p2.greedy_min_cut(
        model=model, label_token_ids=lti, bundle=bundle, layer_label=lab, layer_idx=layer_idx,
        candidate_positions=pool, correct_label=correct, clean_prob=sc.clean_prob,
        scrub_prob=sc.scrub_prob, harm=sc.harm, thr=THR)
    k = len(cut)
    rec: Dict[str, Any] = {
        "prompt_id": row["prompt_id"], "family": row["prompt_family"], "pack": row["lexical_pack"],
        "correct": correct, "harm": sc.harm, "valid": True, "pool": pool, "pool_size": len(pool),
        "cut_found": k > 0, "cut": sorted(cut), "cut_size": k, "cut_restore": rs, "cut_ablate": as_,
        "logical_set": logical, "cut_equals_logical": sorted(cut) == logical,
        "cut_roles": [roles.get(p, "?") for p in sorted(cut)],
        "ref_cut": ref_cut, "ref_match": (None if ref_cut is None else sorted(ref_cut) == sorted(cut)),
    }
    sets: Dict[str, List[int]] = {"logical_set": logical}
    if k > 0:
        sets["dual_cut"] = sorted(cut)
        # (1) single-position activation patching
        single = {p: sc.dual([p]) for p in pool}
        sets["act_patch_min"] = top_k({p: min(_f(v[0]), _f(v[1])) for p, v in single.items()}, k)
        sets["act_patch_restore"] = top_k({p: v[0] for p, v in single.items()}, k)
        sets["act_patch_ablate"] = top_k({p: v[1] for p, v in single.items()}, k)
        # (2) one-sided greedy searches (first k picks)
        sets["greedy_restore_only"] = greedy_order(sc.restore_only, pool, k)
        sets["greedy_ablate_only"] = greedy_order(sc.ablate_only, pool, k)
        # (3) gradient methods; competitor = counterfactual's argmax (or best other label)
        alt = competitor_label(bundle, correct)
        tgt_id, alt_id = int(lti[correct]), int(lti[alt])
        h_c, h_s = bundle.clean_hidden[lab], bundle.scrubbed_hidden[lab]
        grad_err = embeds_path_ok(model, ce_, lti, bundle.clean_probs)
        rec["embeds_path_max_prob_diff"] = grad_err
        try:
            est_n = atp_estimate(model, ce_, layer_idx, tgt_id, alt_id, h_c, h_s)
            est_d = atp_estimate(model, cf_, layer_idx, tgt_id, alt_id, h_s, h_c)
            sets["atp_noising"] = top_k({p: abs(float(est_n[p])) for p in pool}, k)
            sets["atp_denoising"] = top_k({p: abs(float(est_d[p])) for p in pool}, k)
            ig, ig_err, ig_dm = integrated_gradients(model, ce_, cf_, tgt_id, alt_id, args.ig_steps, args.ig_batch)
            rec["ig_completeness_err"] = ig_err
            rec["ig_rel_err"] = ig_err / max(abs(ig_dm), 1e-6)
            rec["ig_steps"] = args.ig_steps
            sets["ig_counterfactual"] = top_k({p: abs(float(ig[p])) for p in pool}, k)
            gx = grad_x_input(model, ce_, tgt_id, alt_id)
            sets["grad_x_input"] = top_k({p: float(gx[p]) for p in pool}, k)
        except Exception as exc:  # OOM or an unexpected gradient path: keep the case, drop grad baselines
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            rec["grad_error"] = repr(exc)[:300]
            print(f"    [warn] gradient baselines skipped for {row['prompt_id']}: {rec['grad_error']}", flush=True)
        sets["token_swap_loo"] = top_k(token_swap_loo(model, lti, ce_, cf_, pool, correct, sc.clean_prob), k)

    # (d) in-sample scoring on the selection counterfactual A
    rec["in_sample"] = {name: set_record(sc, S, cut, logical) for name, S in sets.items()}
    for name, S in sets.items():
        rec["in_sample"][name]["roles"] = [roles.get(p, "?") for p in S]
    if k > 0:
        rec["in_sample_random_null"] = p2.permutation_null(
            model=model, label_token_ids=lti, bundle=bundle, layer_label=lab, layer_idx=layer_idx,
            cut_size=k, pool_positions=pool, exclude=cut, correct_label=correct,
            clean_prob=sc.clean_prob, scrub_prob=sc.scrub_prob, harm=sc.harm,
            n_samples=args.n_null, rng=rng, thr=THR)

    # (b,c) held-out counterfactuals
    held: List[Dict[str, Any]] = []
    cfs = rc.fresh_counterfactuals(ce, row, args.n_cf, key=f"{args.model_key}|{row['lexical_pack']}")
    for cf_row in cfs:
        h = {"cf_index": cf_row["_cf_index"], "cf_answer": cf_row["_cf_answer"]}
        try:
            b2 = make_bundle(model, tok, lti, cf_row, layer_idx, lab)
        except RuntimeError:
            h["status"] = "misaligned"
            held.append(h)
            continue
        sc2 = Scorer(model, lti, b2, lab, layer_idx, correct)
        h["harm"] = sc2.harm
        h["cf_model_correct"] = b2.scrubbed_argmax == cf_row["_cf_answer"]
        if not (b2.clean_argmax == correct and sc2.harm >= args.harm_threshold):
            h["status"] = "inadmissible"
            held.append(h)
            continue
        h["status"] = "ok"
        res = {}
        for name, S in sets.items():
            rs2, as2, ra2, aa2 = sc2.dual(S)
            res[name] = {"pass": p2.qualifies(rs2, as2, ra2, aa2, correct, THR), "restore": rs2,
                         "ablate": as2, "steer_to_cf_answer": aa2 == cf_row["_cf_answer"]}
        h["sets"] = res
        if k > 0 and len(pool) >= k:
            q = st = 0
            for _ in range(args.n_null_ho):
                samp = rng.sample(pool, k)
                rs2, as2, ra2, aa2 = sc2.dual(samp)
                q += int(p2.qualifies(rs2, as2, ra2, aa2, correct, THR))
                st += int(aa2 == cf_row["_cf_answer"])
            h["random_pass"] = q / args.n_null_ho
            h["random_steer"] = st / args.n_null_ho
        held.append(h)
    rec["held_out"] = held
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def reference_cuts(model_key: str, pack: str) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {}
    for tag in REF_TAGS:
        f = rc.EXP_DIR / "custom_outputs" / f"{tag}_{model_key}_{pack}_cases.csv"
        if f.exists():
            d = pd.read_csv(f)
            for _, r in d.iterrows():
                if bool(r.get("valid_case", False)) and bool(r.get("cut_found", False)):
                    out[str(r["prompt_id"])] = json.loads(str(r["min_cut_positions_json"]))
            if out:
                print(f"[exp1] reference cuts from {f.name}: {len(out)}", flush=True)
                return out
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--model-id", default=None, help="override MODEL_SPECS model id (smoke tests)")
    ap.add_argument("--packs", nargs="+", default=["pack_a"])
    ap.add_argument("--families", nargs="+", default=rc.SELECTOR_FAMILIES)
    ap.add_argument("--max-examples", type=int, default=60)
    ap.add_argument("--max-valid", type=int, default=60)
    ap.add_argument("--layer-label", default="half")
    ap.add_argument("--layer-frac", type=float, default=None,
                    help="explicit depth fraction (layer = round(frac*n), as in the layer sweep); overrides --layer-label")
    ap.add_argument("--n-cf", type=int, default=4, help="held-out counterfactuals per case")
    ap.add_argument("--n-null", type=int, default=40, help="in-sample random draws per case")
    ap.add_argument("--n-null-ho", type=int, default=20, help="random draws per held-out counterfactual")
    ap.add_argument("--ig-steps", type=int, default=32)
    ap.add_argument("--ig-batch", type=int, default=4)
    ap.add_argument("--harm-threshold", type=float, default=0.20)
    ap.add_argument("--tag", default="exp1")
    args = ap.parse_args()

    out_dir = rc.ensure_out()
    model_id = args.model_id or str(ce.MODEL_SPECS[args.model_key]["model_id"])
    print(f"[exp1] loading {model_id}", flush=True)
    model, tok = ce.load_model_and_tokenizer(model_id)
    for prm in model.parameters():
        prm.requires_grad_(False)
    lti = ce.resolve_single_token_ids(tok, ce.LABELS)
    n_layers = ce.infer_num_layers(model)
    if args.layer_frac is not None:
        layer_idx = max(1, min(n_layers - 1, int(round(args.layer_frac * n_layers))))
    else:
        layer_idx = ce.resolve_layer_index(n_layers, args.layer_label)
    lab = f"L{layer_idx}"
    rows_all = ce.jsonl_load(rc.EXP_DIR / "prompts.jsonl")
    try:
        for pack in args.packs:
            path = out_dir / f"{args.tag}_{args.model_key}_{pack}.jsonl"
            done = {r["prompt_id"]: r for r in rc.jsonl_read(path)}
            n_valid = sum(1 for r in done.values() if r.get("valid"))
            refs = reference_cuts(args.model_key, pack)
            rng = rc.stable_rng(f"r1exp1|{args.model_key}|{pack}")
            rows = [r for r in rows_all if str(r["lexical_pack"]) == pack
                    and str(r["prompt_family"]) in set(args.families)
                    and 1 <= int(r["example_rank"]) <= args.max_examples]
            rows.sort(key=lambda r: (int(r["example_rank"]), str(r["prompt_family"])))
            print(f"[exp1] {args.model_key}/{pack}: {len(rows)} prompts, layer {layer_idx}/{n_layers}, "
                  f"resume with {len(done)} done ({n_valid} valid)", flush=True)
            for row in rows:
                if n_valid >= args.max_valid:
                    break
                if row["prompt_id"] in done:
                    continue
                try:
                    bundle = make_bundle(model, tok, lti, row, layer_idx, lab)
                except RuntimeError:
                    rc.jsonl_append(path, {"prompt_id": row["prompt_id"], "valid": False, "reason": "misaligned"})
                    continue
                correct = str(row["correct_label"])
                harm = float(bundle.clean_probs[correct]) - float(bundle.scrubbed_probs[correct])
                if not (bundle.clean_argmax == correct and harm >= args.harm_threshold):
                    rc.jsonl_append(path, {"prompt_id": row["prompt_id"], "valid": False, "reason": "inadmissible",
                                           "harm": harm, "clean_correct": bundle.clean_argmax == correct})
                    continue
                rec = run_case(args, model, tok, lti, row, bundle, lab, layer_idx,
                               refs.get(str(row["prompt_id"])), rng)
                rec.update(model_key=args.model_key, layer_idx=layer_idx, n_layers=n_layers)
                rc.jsonl_append(path, rec)
                n_valid += 1
                ho_ok = sum(1 for h in rec["held_out"] if h.get("status") == "ok")
                print(f"  [{n_valid:3d}] {row['prompt_id']} k={rec['cut_size']} "
                      f"logical={rec['cut_equals_logical']} ref_match={rec['ref_match']} "
                      f"heldout_ok={ho_ok} ({rec['seconds']}s)", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            print(f"[exp1] {args.model_key}/{pack}: {n_valid} valid cases -> {path}", flush=True)
    finally:
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
