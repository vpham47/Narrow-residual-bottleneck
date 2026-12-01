"""Panel a -- dose-response curve (GPU job, run on the HPC).

For each admissible case, scores restore/ablate as a function of prefix size k
under FOUR orderings of the same candidate pool (bundle.relevant_positions):

  1. greedy   -- the paper's own greedy forward-selection order, scored at
     EVERY intermediate k, stopped at k_stop (first dual-qualification) exactly
     like phase2_finer_cut.greedy_min_cut already does. NOT continued past
     qualification (that would re-evaluate all remaining candidates at every
     extra step for no scientific payoff -- the honest claim is "the located
     ordering saturates at k=2", not "here is what happens if we keep going").
  2. importance -- rank positions once by single-position marginal JOINT
     importance (hardnull_greedyval.single_position_importance,
     min(restore_1, ablate_1)), then score the cumulative prefix at every
     k = 1..|pool|. This is the paper's own importance ranking.
  3. importance_restore_only -- rank positions by their individual RESTORE
     contribution alone (not the joint min), then score prefixes the same
     way. Added because greedy optimizes min(restore,ablate) while (2) ranks
     by a joint criterion too -- part of the greedy/importance gap could be
     objective mismatch (greedy targets sufficiency+necessity jointly,
     importance's ranking already folds in necessity) rather than a real
     method difference. This ordering gives importance its best shot on the
     sufficiency axis specifically, isolating that confound.
  4. random -- at every k = 1..|pool|, draw --n-random random size-k subsets
     and score EACH draw individually (NOT averaged within the case -- every
     draw is its own output row, draw_idx 0..n_random-1). This is NOT the
     permutation null (which is a fixed-k pass-rate) -- it is the raw SCORE
     of each random draw across k, a different object; keep that distinction
     in the paper's caption.

Every row also carries the two ARGMAX conditions from the paper's exact dual
qualification rule (Eq. 4: restore>=thr AND ablate>=thr AND argmax_res==y*
AND argmax_abl!=y*), not just the two scores -- argmax_res_correct and
argmax_abl_flipped -- so a downstream plot can reproduce the paper's actual
qualifies() predicate instead of approximating it with the score threshold
alone (an earlier version of this script discarded these; a reviewer-facing
figure comparing this data to Table 1's numbers needs them to be the same
statistic).

Output is per-(case, ordering, k[, draw_idx]) rows -- no averaging happens
before the score reaches disk. The plotting script (viz/panelA_plot.py)
scatters every individual point directly; it does not collapse to a mean or
a bootstrap band.

Caveats to carry into the figure caption (do not silently drop):
  - pool size varies by prompt family/pack (observed: 16 for the mode_pick
    family used so far) -- NOT the "~10 positions" Section 4.1 describes for
    the benchmark in aggregate; reconcile against the actual per-family pool
    before quoting Section 4.1 alongside this figure, and set axis limits to
    THIS run's actual pool size, not an assumed one.
  - all curves converge to 1.0 at k=|pool| by construction (Section 3.3:
    patching the full evidence region gives 1) -- expected, not a bug.
  - real-data overlays (SQuAD pool~13.5, NQ~98.8) are NOT run here; pool sizes
    differ too sharply to overlay on a raw-k axis without normalizing to
    k/|pool| first.

Usage (HPC):
    python panelA_dose_response.py --workspace . --model-key qwen_instruct_7b \
        --packs pack_a pack_b --max-examples 60 --max-valid-per-cell 40 \
        --n-random 20 --tag panelA
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import torch

import custom_experiment as ce
import phase2_finer_cut as p2
import hardnull_greedyval as rh


def pd_notna(x) -> bool:
    return x == x  # nan-safe without importing pandas here for a one-liner


def _argmax_flags(ra: str, aa: str, correct_label: str) -> Dict[str, bool]:
    """The two ARGMAX conditions from the paper's exact dual_qualifies (Eq. 4),
    kept separate from the score thresholds so a downstream plot can AND them
    in itself rather than trust a pre-baked boolean."""
    return {"argmax_res_correct": bool(ra == correct_label), "argmax_abl_flipped": bool(aa != correct_label)}


def greedy_trajectory(
    *, model, label_token_ids, bundle, layer_label, layer_idx, pool: List[int],
    correct_label, clean_prob, scrub_prob, harm, thr=0.8,
) -> Tuple[List[Dict[str, Any]], List[int]]:
    """Same loop as p2.greedy_min_cut, but records every intermediate k instead
    of only returning the final qualifying set. Stops at first qualification
    (k_stop), same semantics as the paper's own search -- not continued further."""
    chosen: List[int] = []
    remaining = list(pool)
    traj: List[Dict[str, Any]] = []
    while remaining:
        best_pos, best_min, best_scores = None, -math.inf, None
        for pos in remaining:
            trial = chosen + [pos]
            rs, as_, ra, aa = p2.joint_scores_for_positions(
                model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
                layer_idx=layer_idx, positions=trial, correct_label=correct_label,
                clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm,
            )
            m = min(rs if pd_notna(rs) else -9.0, as_ if pd_notna(as_) else -9.0)
            if m > best_min:
                best_min, best_pos, best_scores = m, pos, (rs, as_, ra, aa)
        chosen.append(best_pos)
        remaining.remove(best_pos)
        rs, as_, ra, aa = best_scores
        traj.append({"k": len(chosen), "restore": rs, "ablate": as_, **_argmax_flags(ra, aa, correct_label)})
        if p2.qualifies(rs, as_, ra, aa, correct_label, thr):
            break
    return traj, chosen


def _prefix_curve(
    *, model, label_token_ids, bundle, layer_label, layer_idx, ranked: List[int],
    correct_label, clean_prob, scrub_prob, harm,
) -> List[Dict[str, Any]]:
    """Score the cumulative prefix of a FIXED position ordering at every k --
    shared by importance (joint-ranked) and importance_restore_only (ranked
    by restore alone), which differ only in how `ranked` was produced."""
    out = []
    for k in range(1, len(ranked) + 1):
        rs, as_, ra, aa = p2.joint_scores_for_positions(
            model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
            layer_idx=layer_idx, positions=ranked[:k], correct_label=correct_label,
            clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm,
        )
        out.append({"k": k, "restore": rs, "ablate": as_, **_argmax_flags(ra, aa, correct_label)})
    return out


def importance_curve(
    *, model, label_token_ids, bundle, layer_label, layer_idx, pool: List[int],
    correct_label, clean_prob, scrub_prob, harm,
) -> List[Dict[str, Any]]:
    """Rank by JOINT single-position importance (min(restore_1, ablate_1)) --
    the paper's own importance ranking."""
    imp = rh.single_position_importance(
        model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
        layer_idx=layer_idx, positions=pool, correct_label=correct_label,
        clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm,
    )
    ranked = [p for p, _ in sorted(imp.items(), key=lambda kv: kv[1], reverse=True)]
    return _prefix_curve(model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
                          layer_idx=layer_idx, ranked=ranked, correct_label=correct_label,
                          clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm)


def single_position_restore_only(
    *, model, label_token_ids, bundle, layer_label, layer_idx, positions: List[int],
    correct_label, clean_prob, scrub_prob, harm,
) -> Dict[int, float]:
    """Per-position RESTORE score alone (not min(restore,ablate)) -- gives an
    importance-style ranking its best shot on the sufficiency axis only, to
    isolate objective mismatch (greedy optimizes the joint min; the paper's
    importance ranking already folds in necessity) from a real method gap."""
    scores = {}
    for pos in positions:
        rs, as_, ra, aa = p2.joint_scores_for_positions(
            model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
            layer_idx=layer_idx, positions=[pos], correct_label=correct_label,
            clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm,
        )
        scores[pos] = float(rs) if pd_notna(rs) else -9.0
    return scores


def importance_restore_only_curve(
    *, model, label_token_ids, bundle, layer_label, layer_idx, pool: List[int],
    correct_label, clean_prob, scrub_prob, harm,
) -> List[Dict[str, Any]]:
    imp = single_position_restore_only(
        model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
        layer_idx=layer_idx, positions=pool, correct_label=correct_label,
        clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm,
    )
    ranked = [p for p, _ in sorted(imp.items(), key=lambda kv: kv[1], reverse=True)]
    return _prefix_curve(model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
                          layer_idx=layer_idx, ranked=ranked, correct_label=correct_label,
                          clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm)


def random_curve(
    *, model, label_token_ids, bundle, layer_label, layer_idx, pool: List[int],
    correct_label, clean_prob, scrub_prob, harm, n_random: int, rng: random.Random,
) -> List[Dict[str, Any]]:
    """One row per INDIVIDUAL random draw (not averaged within the case) --
    the plotting script needs every draw as its own point, not a per-case
    mean, so no aggregation happens before the score ever reaches disk."""
    out = []
    for k in range(1, len(pool) + 1):
        for draw_idx in range(n_random):
            sample = rng.sample(pool, k)
            rs, as_, ra, aa = p2.joint_scores_for_positions(
                model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
                layer_idx=layer_idx, positions=sample, correct_label=correct_label,
                clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm,
            )
            out.append({"k": k, "restore": rs, "ablate": as_, "draw_idx": draw_idx,
                        **_argmax_flags(ra, aa, correct_label)})
    return out


def evaluate_case_dose_response(
    *, model, label_token_ids, bundle, layer_label, n_random, rng, harm_threshold=0.20, thr=0.8,
) -> List[Dict[str, Any]]:
    row = bundle.row
    correct_label = str(row["correct_label"])
    clean_prob = float(bundle.clean_probs[correct_label])
    scrub_prob = float(bundle.scrubbed_probs[correct_label])
    harm = clean_prob - scrub_prob
    valid = bool(bundle.clean_argmax == correct_label and harm >= harm_threshold)
    if not valid:
        return []
    layer_idx = ce.resolve_layer_index(bundle.num_layers, layer_label)
    pool = bundle.relevant_positions
    if len(pool) < 2:
        return []

    common = {"prompt_id": str(row["prompt_id"]), "prompt_family": str(row["prompt_family"]),
              "lexical_pack": str(row["lexical_pack"]), "correct_label": correct_label,
              "pool_size": len(pool), "harm": harm}

    rows: List[Dict[str, Any]] = []

    def _emit(ordering: str, pts: List[Dict[str, Any]]):
        for pt in pts:
            rows.append({**common, "ordering": ordering, "k": pt["k"], "k_frac": pt["k"] / len(pool),
                         "restore": pt["restore"], "ablate": pt["ablate"], "draw_idx": pt.get("draw_idx", 0),
                         "argmax_res_correct": pt["argmax_res_correct"],
                         "argmax_abl_flipped": pt["argmax_abl_flipped"]})

    traj, _ = greedy_trajectory(
        model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
        layer_idx=layer_idx, pool=pool, correct_label=correct_label,
        clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm, thr=thr,
    )
    _emit("greedy", traj)

    _emit("importance", importance_curve(
        model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
        layer_idx=layer_idx, pool=pool, correct_label=correct_label,
        clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm,
    ))

    _emit("importance_restore_only", importance_restore_only_curve(
        model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
        layer_idx=layer_idx, pool=pool, correct_label=correct_label,
        clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm,
    ))

    _emit("random", random_curve(
        model=model, label_token_ids=label_token_ids, bundle=bundle, layer_label=layer_label,
        layer_idx=layer_idx, pool=pool, correct_label=correct_label,
        clean_prob=clean_prob, scrub_prob=scrub_prob, harm=harm, n_random=n_random, rng=rng,
    ))

    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--packs", nargs="+", default=["pack_a", "pack_b"])
    ap.add_argument("--max-examples", type=int, default=60)
    ap.add_argument("--layer-label", default="half")
    ap.add_argument("--n-random", type=int, default=20,
                     help="random draws per k for the random-prefix curve (dominant cost knob)")
    ap.add_argument("--max-valid-per-cell", type=int, default=40)
    ap.add_argument("--load-in-8bit", action="store_true")
    ap.add_argument("--families", nargs="+", default=None)
    ap.add_argument("--tag", default="panelA")
    args = ap.parse_args()

    workspace = Path(args.workspace).resolve()
    rows_all = ce.jsonl_load(workspace / "prompts.jsonl")
    if args.families:
        rows_all = [r for r in rows_all if str(r["prompt_family"]) in set(args.families)]
    ranks = set(range(1, args.max_examples + 1))
    spec = ce.MODEL_SPECS[args.model_key]
    print(f"[panelA] loading {spec['model_id']} ...", flush=True)
    model, tokenizer = ce.load_model_and_tokenizer(str(spec["model_id"]), load_in_8bit=args.load_in_8bit)
    label_token_ids = ce.resolve_single_token_ids(tokenizer, ce.LABELS)
    try:
        for pack in args.packs:
            rng = random.Random(zlib.crc32(f"panelA|{args.model_key}|{pack}".encode()) & 0xFFFFFFFF)
            rows = [r for r in rows_all if int(r["example_rank"]) in ranks and str(r["lexical_pack"]) == pack]
            print(f"[panelA] {args.model_key}/{pack}: {len(rows)} prompts", flush=True)
            records: List[Dict[str, Any]] = []
            n_valid = 0
            for i, row in enumerate(rows):
                if n_valid >= args.max_valid_per_cell:
                    break
                bundle = p2.build_finer_bundle(
                    model=model, tokenizer=tokenizer, label_token_ids=label_token_ids,
                    row=row, layer_labels=[args.layer_label],
                )
                case_rows = evaluate_case_dose_response(
                    model=model, label_token_ids=label_token_ids, bundle=bundle,
                    layer_label=args.layer_label, n_random=args.n_random, rng=rng,
                )
                if case_rows:
                    n_valid += 1
                    for r in case_rows:
                        r["model_key"] = args.model_key
                        r["pack"] = pack
                    records.extend(case_rows)
                if (i + 1) % 10 == 0:
                    print(f"    ... {i+1}/{len(rows)} (valid scored={n_valid})", flush=True)
            df = pd.DataFrame(records)
            out_path = workspace / "custom_outputs" / f"{args.tag}_{args.model_key}_{pack}_doseresponse.csv"
            df.to_csv(out_path, index=False)
            print(f"    [{pack}] wrote {out_path} ({len(df)} rows, {n_valid} cases)", flush=True)
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print("[panelA] done. Copy custom_outputs/panelA_*_doseresponse.csv back and run viz/panelA_plot.py")


if __name__ == "__main__":
    main()
