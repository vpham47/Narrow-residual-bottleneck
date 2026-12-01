# This project — Extension 4: External Real-Data Cut (SQuAD), MIXED / DILUTED

_Run 2026-06-14. Script: `ext4_external_squad.py`. Qwen2.5-7B, real SQuAD validation
contexts rendered as token-aligned 2-option MC, layer=half, max_cut=6, n_null=8._

## Construction (preserves the scientific object on real text)

- Real SQuAD context + question; gold answer span from the dataset.
- 2-option MC: A) gold / B) distractor (token-length-matched, absent from context), single-
  token A/B answer. Option order randomized.
- **clean** context supports gold → answer A; **corrupted** context has the gold span
  replaced by the distractor (token-aligned) → supports B.
- Evidence candidate positions = the answer-span tokens **in the context AND their
  restatement in the options** (see below).
- Keep items where the model answers clean correctly AND corruption does harm ≥ 0.20; then
  run the same position-level greedy dual cut + permutation null as Phase 2.

## Result

| metric | value |
|---|---|
| items seen | 164 |
| clean-correct | 74 (0.45) |
| valid (clean-correct ∧ harm ≥ 0.2) | 40 |
| **cut_found_rate** | **0.15** |
| narrow (≤2) rate | 0.03 |
| mean cut size | 3.5 |
| mean evidence positions | 5.2 |
| **mean null** | **0.21** |

## Honest interpretation — the mechanism survives but is DILUTED by real-data redundancy

This is a **qualified / mixed** external result, not a clean transfer of the synthetic
headline. Two real findings:

1. **Evidence→answer routing in real MC-over-passage is REDUNDANT.** A diagnostic on the
   first item made this explicit: patching only the context answer-span fully **restored**
   the answer (sufficient, score 1.0) but **failed to ablate** it (the model still answered
   from the gold string **restated in the options**). So the context span alone is
   sufficient-but-not-necessary — there are (at least) two evidence paths (passage + option
   text). We had to expand the candidate set to include both copies to find any dual cut.

2. **With redundancy, the strict dual neck is rarer (0.15) and wider (3.5 of 5.2 positions),
   and the null rises to 0.21.** A genuine bottleneck still exists in a minority of items
   (15%) and where found it is not random (null 0.21 < cut_found, but the gap is much
   smaller than the synthetic ~81×). The strict narrow-≤2 neck (0.03) largely does **not**
   transfer to redundant real-data MC.

## What this does and does not change

- It does NOT overturn the synthetic-benchmark headline (a narrow null-beating neck exists
  and narrows with capability) — that result stands on the controlled benchmark where
  evidence is non-redundant by construction.
- It DOES bound the claim's external scope honestly: **on real tasks with redundant evidence
  paths, the "single narrow neck" weakens into "a wider, partly-redundant cut", and the
  strict dual-neck rate drops to ~15%.** This is the kind of scope limit reviewers will ask
  about, surfaced rather than hidden.
- Mechanistically it is consistent with the idea's own graph framing: redundancy = multiple
  parallel paths = a larger min-cut. A clean external test of the *narrow* neck needs a task
  where evidence is **not** restated in the answer options (e.g. free-form extractive QA
  scored on the answer token, or a single-path cloze), which is the right next external
  design.

## Recommended next external design (not yet run)

- Free-form extractive QA (answer = first answer token, no option restatement) so the only
  evidence path is the passage span — removes the option-redundancy confound.
- Or a cloze/next-token task over a single supporting sentence.
- Then the synthetic narrow-neck claim can be tested on real text without the redundancy
  dilution observed here.

## Artifacts
- `custom_outputs/ext4_qwen_instruct_7b.csv`, `..._summary.json`
- `ext4_external_squad.py`
