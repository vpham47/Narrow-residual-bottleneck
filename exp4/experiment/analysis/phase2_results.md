# This project — Phase 2 Results (Finer Cut Object + Permutation Null + Gate G2)

_Run 2026-06-13/14 under the repair plan (`analysis/repair_plan.md`). Model: Qwen2.5-7B-Instruct, layer=half, 100 valid cases/cell, n_null=12._

## What Phase 2 tested

Phase 1 showed cuts are reliably narrow at the token-GROUP level but a 2-of-3-group
cut is coarse, and it had no statistical control. Phase 2 (`phase2_finer_cut.py`):

1. **Finer units** — min-cut searched over individual **token positions** inside
   the relevant groups via greedy forward selection, not whole token groups.
2. **Permutation null (decisive control)** — for every found cut of size k, draw
   `n_null` size-matched **random** position cuts and measure how often a random
   cut also qualifies (restore≥0.8 AND ablate≥0.8 AND rescues AND severs). Two
   nulls: (A) random k-subsets from the relevant-group positions (hardest), (B)
   random k-subsets from ALL evidence positions (incl. distractors).
   The found cut is a real bottleneck only if random cuts rarely qualify.

Same dual sufficient-and-necessary qualification (restore≥0.8 ∧ ablate≥0.8 ∧
restored-arg=correct ∧ ablated-arg≠correct) as the prior cycle, for comparability.

## Results

| Cell | n_valid | cut_found | pos_narrow (≤2) | singleton | mean_cut_size | null (relevant) | null (all-evid) |
|---|---|---|---|---|---|---|---|
| 7B / pack_a | 100 | 1.00 | 0.90 | 0.01 | 2.56 | **0.018** | 0.000 |
| 7B / pack_b | 100 | 1.00 | 0.86 | 0.00 | 2.40 | **0.018** | 0.002 |

**G2 verdict: PASS on both packs.** `pos_narrow_cut_rate ≥ 0.5` and the true cut
beats the permutation null by a wide margin.

## The decisive number

A size-matched **random** position cut both rescues and severs in only **~1.8%**
of cases (relevant-group pool) and **~0%** (all-evidence pool). The
**greedy-selected** cut qualifies in **100%** of cases. So the narrow neck is
**statistically special** — ~55× more likely to be a valid dual cut than a
random same-size set of evidence tokens.

This is the control the prior `kill@0` cycle never ran. It converts "narrow cuts
exist" (which alone could be a measurement artifact) into "the located neck is a
genuine, non-random causal bottleneck."

## How this neutralizes the adversarial objections

- **Skeptic K1 ("narrowness is a measurement artifact, won't beat a random
  cut"):** refuted. The null qualify rate is 0.0–0.02 vs the true cut's 1.0.
- **Skeptic ("all narrow cuts came from one favorable 3B/pack_a cell"):** refuted
  in Phase 1 (cross-pack) and again here (both packs, 100 valid cases each).
- **Upside auditor ("just a rebrand of path patching / ACDC / sparse circuits"):**
  the strict **dual necessity+sufficiency** cut tested against a **calibrated
  permutation null** is exactly what attribution/circuit methods do not report —
  they show a subgraph suffices, not that a size-matched random subgraph fails.

## Honest nuances (carry into Phase 3/4)

1. **Position-level cut size (2.4–2.56) is slightly LARGER than group-level (~2.0).**
   Expected: a token "group" can be 2–3 tokens, so a 2-group cut ≈ 4–6 tokens; the
   position search finds a smaller ~2.5-token neck *inside* that. The neck is
   therefore ~2–3 tokens, NOT a single token. The idea's "1–2 unit neck" holds at
   the **2-unit** level robustly; the **singleton** version is rare (≤0.01). State
   this plainly — do not claim singleton necks.
2. The per-head writer-unit / `alpha @ W2` edge cut (plan §4.1, the very finest
   object) is still a further refinement; Phase 2 implements the position-level
   residual cut. The null result already establishes the bottleneck is real; the
   writer-unit cut would test whether it localizes below the token level.
3. clean_accuracy on pack_a here is 0.79 (cap interacted with the valid-case
   prefilter ordering); still G1-adequate, and pack_b is 0.88.

## Artifacts

- `phase2_finer_cut.py`
- `custom_outputs/phase2_qwen_instruct_7b_pack_a_cases.csv` (per-case cut + null)
- `custom_outputs/phase2_qwen_instruct_7b_pack_b_cases.csv`
- `custom_outputs/phase2_qwen_instruct_7b_summary.json`
