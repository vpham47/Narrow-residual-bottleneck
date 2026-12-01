#!/usr/bin/env python3
"""This project -- E2: extend the synthetic benchmark's prompt pool (Qwen2.5 ladder only).

experiment_plan.md's own E2 protocol asks to "expand the Qwen2.5 ladder toward ~300+
matched prompts (roughly double current 153)". prompts.jsonl currently only has 60 unique
example_ranks (240 rows/pack, 480 total) -- every existing phase2_finer_cut.py run already
uses the ENTIRE pool, so there is no more data to extract without generating new examples.

custom_experiment.build_case_row is a pure, deterministic function of
(pack, family, example_rank): a per-rank RNG seeded by zlib.crc32(f"{pack}|{family}|{rank}")
draws a fresh label assignment while preserving every structural invariant the cut search
depends on (single-token color labels, balanced selector bits, guaranteed measurable harm
on scrub). It is not reading from a fixed pool that runs out -- it SYNTHESIZES each row, so
it can produce rank 61+ exactly as it produces rank 1-60.

SAFETY: before writing anything, this script regenerates ranks 1..60 from the SAME
generator and diffs them field-by-field against the existing prompts.jsonl. Verified
locally (480/480 rows, zero mismatches) before this script was written; re-verified here at
runtime as a hard gate -- if the regenerated content doesn't exactly match what's already on
disk for the OLD ranks, this aborts and writes nothing, rather than silently corrupting the
shared benchmark file every other experiment in this repo depends on.

Usage:
  python3 extend_prompts.py --new-max-rank 120
Then run_e2_qwen_extend.sh processes only the NEW ranks (61-120) through the existing
Qwen2.5 1.5B/3B/7B/14B checkpoints -- no new models, no recomputing ranks you already have.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import custom_experiment as ce

COMPARE_FIELDS = [
    "observation", "registry", "alpha_track", "beta_track", "tool_code", "mode_code",
    "switch_code", "claim_code", "prompt_id", "case_id", "latent_case_id",
]


def load_existing(path: Path) -> dict:
    existing = {}
    if not path.exists():
        return existing
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = (str(r["lexical_pack"]), str(r["prompt_family"]), int(r["example_rank"]))
            existing[key] = r
    return existing


def verify_reproducibility(existing: dict, old_max_rank: int) -> int:
    """Regenerate every existing rank from build_case_row and diff field-by-field.
    Returns the number of mismatches (0 = safe to proceed)."""
    mismatches = 0
    for pack in ["pack_a", "pack_b"]:
        for family_idx, fam in enumerate(ce.FAMILY_NAMES):
            for rank in range(1, old_max_rank + 1):
                key = (pack, fam, rank)
                if key not in existing:
                    continue
                regen = ce.build_case_row(pack, fam, family_idx, rank)
                regen["correct_label"] = ce.compute_target_label(regen)
                for field in COMPARE_FIELDS:
                    if field not in regen:
                        continue
                    if str(existing[key].get(field)) != str(regen.get(field)):
                        mismatches += 1
                        print(f"[MISMATCH] {key} field={field} "
                              f"existing={existing[key].get(field)!r} regen={regen.get(field)!r}")
    return mismatches


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=".")
    ap.add_argument("--old-max-rank", type=int, default=60,
                    help="the current highest example_rank already in prompts.jsonl")
    ap.add_argument("--new-max-rank", type=int, default=120,
                    help="generate up through this rank (120 = double the current 60)")
    ap.add_argument("--tokenizer-model-id", default="Qwen/Qwen2.5-7B-Instruct",
                    help="only used to validate prompt token length during generation; "
                         "does not need to match whichever model later analyzes the prompts")
    ap.add_argument("--max-length", type=int, default=900)
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    prompts_path = ws / "prompts.jsonl"

    print(f"[extend] loading existing prompts.jsonl ...")
    existing = load_existing(prompts_path)
    print(f"[extend] {len(existing)} existing rows loaded")

    print(f"[extend] verifying the generator reproduces all existing ranks 1..{args.old_max_rank} "
          f"EXACTLY before touching anything ...")
    mismatches = verify_reproducibility(existing, args.old_max_rank)
    if mismatches > 0:
        print(f"[extend] ABORTING: {mismatches} mismatch(es) found -- the generator does NOT "
              f"reproduce the existing file. Writing nothing. Investigate before proceeding.")
        raise SystemExit(1)
    print(f"[extend] OK: 0 mismatches across {len(existing)} existing rows. Safe to extend.")

    backup_path = prompts_path.with_suffix(".jsonl.bak_before_extend")
    if prompts_path.exists() and not backup_path.exists():
        shutil.copy(prompts_path, backup_path)
        print(f"[extend] backed up original to {backup_path}")

    print(f"[extend] loading tokenizer {args.tokenizer_model_id} (for length validation only) ...")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model_id, trust_remote_code=True, use_fast=True)

    print(f"[extend] generating ranks 1..{args.new_max_rank} (this re-derives the existing "
          f"1..{args.old_max_rank} too, byte-identical per the check above, plus the new "
          f"{args.old_max_rank+1}..{args.new_max_rank} range) ...")
    rows, summary = ce.generate_prompt_rows(
        tokenizer=tokenizer, max_examples=args.new_max_rank, max_length=args.max_length)

    # final safety check: regenerated OLD rows (via the full pipeline, incl. tokenizer-derived
    # "prompt" field) must still match the existing file on every non-tokenizer-derived field.
    new_by_key = {(str(r["lexical_pack"]), str(r["prompt_family"]), int(r["example_rank"])): r for r in rows}
    for key, old_row in existing.items():
        new_row = new_by_key.get(key)
        if new_row is None:
            print(f"[extend] ABORTING: existing row {key} missing from regenerated set.")
            raise SystemExit(1)
        for field in COMPARE_FIELDS:
            if str(old_row.get(field)) != str(new_row.get(field)):
                print(f"[extend] ABORTING: post-generation mismatch {key} field={field}")
                raise SystemExit(1)

    ce.jsonl_write(prompts_path, rows)
    print(f"[extend] wrote {len(rows)} total rows to {prompts_path} "
          f"(was {len(existing)}, now covers ranks 1..{args.new_max_rank})")
    print(f"[extend] {json.dumps(summary, indent=2)}")
    print(f"\nNext: run_e2_qwen_extend.sh processes ONLY the new ranks "
          f"({args.old_max_rank+1}..{args.new_max_rank}) through the existing Qwen2.5 checkpoints.")


if __name__ == "__main__":
    main()
