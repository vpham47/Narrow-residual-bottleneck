# This project — Qwen2.5 Within-Family Scaling Ladder (claim 4) — HONEST RESULT

> ⚠️ **SUPERSEDED for the within-family verdict (2026-06-15).** The "weak/mixed,
> capability-regime-bound" reading below was computed from **naive cross-scale cell means**,
> which are confounded by selection bias (each scale's valid set is a different difficulty
> distribution; hard cases at weak scales are left-censored to "no cut"). The artifact
> investigation (`qwen_ladder_artifact_investigation.md`) shows that with the confound
> controlled — matched-prompt comparison and a within-prompt fixed-effect regression — the
> Qwen ladder **SUPPORTS claim 4** (same prompt, bigger model → narrower cut; FE slope −0.58;
> every matched pair negative & monotone). Read this file for the raw cells, but take the
> *verdict* from the artifact investigation. The naive r=−0.44 is a biased estimator.

> Date: 2026-06-15. Source: `custom_outputs/qwen_ladder_consolidated.json`,
> `summarize_qwen_ladder.py`, figure `analysis/figures/qwen_ladder_cut_size_vs_accuracy.png`.
> Built to give claim 4 a *same-family* scaling test as the most direct hardnull to Tigges
> et al. 2024. **Outcome: the within-family ladder does NOT cleanly strengthen claim 4 —
> reported honestly below, not spun.**

## What was run

Identical position-min-cut + permutation-null protocol (`phase2_finer_cut.py`) on the full
Qwen2.5 instruct ladder, 2 packs each:

| scale | pack | clean_acc | n_valid | cut_found | narrow≤2 | mean cut size | null (rel) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1.5B | a | 0.40 | 27 | 0.81 | 0.37 | 4.09 | 0.042 |
| 1.5B | b | 0.35 | 28 | 0.64 | 0.29 | 3.22 | 0.005 |
| 3B | a | 0.34 | 60 | 0.78 | 0.57 | 2.21 | 0.011 |
| 3B | b | 0.35 | 60 | 0.68 | 0.52 | 2.22 | 0.004 |
| 7B | a | 0.79 | 100 | 1.00 | 0.90 | 2.56 | 0.018 |
| 7B | b | 0.88 | 100 | 1.00 | 0.86 | 2.40 | 0.018 |
| 14B | a | 0.93 | 60 | 1.00 | 1.00 | 2.00 | 0.000 |
| 14B | b | 0.92 | 60 | 1.00 | 0.95 | 2.38 | 0.025 |

Scale-mean cut size: **1.5B 3.66 → 3B 2.22 → 7B 2.48 → 14B 2.19**.

## The honest numbers

- Within-Qwen **cut-size-vs-accuracy Pearson r = −0.44** (8 cells) — **weaker** than the
  headline cross-family/scale **r = −0.79**.
- Cut size is **NOT monotone-decreasing** in scale (3B 2.22 < 7B 2.48).
- Verdict from the summarizer: **WEAK/MIXED**.

## Why — and why this does NOT contradict the headline law

The two small cells (1.5B, 3B) sit at **clean_acc ~0.34–0.40**, barely above the 6-label
random floor (0.167). They are **below the report's capability bar (~0.65)** — exactly the
"underpowered, not law-bearing" regime CLAUDE.md and the prior cycle already flagged. In
that regime:

1. **Few, idiosyncratic valid cases.** 1.5B has only 27–28 valid cases (vs 100 at 7B). The
   validity filter (clean-correct ∧ scrub-harm ≥ 0.2) admits whichever rare prompts the weak
   model happens to get right — not a representative sample.
2. **3B's cut looks "narrow" for the wrong reason.** 3B has a high singleton rate (0.30 on
   pack_a) and mean size 2.2, *narrower* than 7B's 2.48 — but at acc 0.34 this is the few
   easy cases it can do, not evidence of a tighter neck. This single inversion (3B < 7B) is
   what drags r from −0.79 to −0.44 and breaks monotonicity.
3. **Compressed accuracy range among capable cells.** Among the *capable* Qwen cells (7B,
   14B) the accuracy span is only 0.79–0.93, so within-family-capable there is little
   capability spread to drive a slope. The clean −0.79 came from the **cross-family +
   cross-scale spread** (Gemma2-9B 0.65 … Qwen-14B 0.93), which a single family cannot
   reproduce.

**Conclusion: the law is a *capability-regime* law, not a raw parameter law.** It holds where
models are capable enough to do the task (acc ≥ ~0.65: Gemma2-9B 2.63, 7B 2.4–2.56, 14B
2.0–2.38 → narrows with capability). Extending the x-axis down into the underpowered regime
(1.5B/3B at acc ~0.35) adds noisy, non-representative points and weakens the correlation. This
is consistent with — not a contradiction of — the report's existing scope statement.

## Impact on the Tigges hardnull (revised, honest)

This **changes which argument carries the hardnull**:

- The within-Qwen ladder is a **weaker** instrument than hoped — do **not** headline "same
  family, our object narrows monotonically." It does not (r = −0.44, non-monotone).
- The hardnull therefore rests on the **two arguments that DO hold**:
  1. **Object difference** (component count vs position-cut) + **task/regime difference** —
     now *directly evidenced* by the Pythia negative control (same family/range as Tigges,
     our object underpowered there) and echoed here (the law lives in the capable regime).
  2. The **cross-family capability law r = −0.79** over capable cells — the load-bearing
     claim-4 statement — which Tigges (single-family Pythia, component count vs params) does
     not測 and does not contradict.
- **Add a one-line scope sentence to the paper:** "The capability→narrower-cut relationship
  is a property of the capable regime (acc ≳ 0.65); within a single family the capable-cell
  accuracy span is too compressed to recover the cross-family slope, and underpowered
  sub-capability cells (e.g. Qwen2.5-1.5B/3B at acc ≈ 0.35) are off-trend and noisy."

## Bonus (claim 3, holds again)

Every Qwen cell with a found cut beats its size-matched null (null rel 0.000–0.042),
including the underpowered 1.5B/3B cells. The cut-beats-null invariant is unaffected by the
ladder noise — it is genuinely the most robust of the claims.

## What NOT to do

- Do **not** report r = −0.44 as if it strengthens claim 4 — it does not; report it as the
  honest within-family check that **clarifies the law is capability-regime-bound**.
- Do **not** drop the 1.5B/3B cells to "rescue" a cleaner number — that would be exactly the
  cherry-picking the project guardrails forbid. Report all 8 cells; explain the regime.
- Do **not** claim within-family monotonicity. It fails (3B < 7B).

## Reproduce

```bash
WS=experiments/directions/core_method_minimal_causal_cut_compiled_program
for MK in qwen_instruct_1_5b qwen_instruct_3b; do
  $WS/../../../.venv/bin/python $WS/phase2_finer_cut.py --workspace $WS --model-key $MK \
    --packs pack_a pack_b --max-examples 60 --layer-label half --n-null 12 \
    --max-valid-per-cell 60 --tag phase2
done
$WS/../../../.venv/bin/python $WS/summarize_qwen_ladder.py
```
(7B = `phase2_qwen_instruct_7b_*`, 14B = `phase3_qwen_instruct_14b_*` already on disk.)
