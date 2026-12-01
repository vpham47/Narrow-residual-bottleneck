# This project — Ext-4b null investigation: DESIGN flaw, fixable (not a real-text limit)

_2026-06-14. Investigating whether Ext-4b's uninformative permutation null (0.52–0.68) is a
code/design problem or a genuine limitation of real free-form QA._

## Verdict: DESIGN flaw in the candidate/null pool. Fixable.

## Root cause (code-level)

In `ext4b_freeform_qa.py`:
- line 64: `ev = [...]` = **only the gold answer-span tokens** (~2.6 tokens).
- line 209: cut-search candidates `remaining = list(ev)` — the span only.
- line 225: null sampling `samp = rng.sample(ev, len(cut))` — drawn from the **same ~2.6-token
  span**.

So a size-matched random subset (size ~1.4) of a ~2.6-token pool frequently coincides with
the cut itself → null qualify 0.52–0.68. The null has no room to discriminate because the
pool has no non-evidence members. This is the SAME mistake the synthetic benchmark avoids:
there the prompt carries distractor groups, so "narrow" and the null are measured against a
larger pool.

## Second finding: causal downstream contamination (why you can't naively use "all context")

Diagnostic at layer L (Qwen2.5-7B, SQuAD free-form), per item, counting positions where
‖clean_hidden − scrub_hidden‖ > 1e-3:

| item | span tokens | context tokens | positions changed BEFORE span | AT span | AFTER span |
|---|---|---|---|---|---|
| 1 | 3 | 279 | **0** | 3/3 | 224 |
| 2 | 1 | 170 | **0** | 1/1 | 139 |
| 3 | 3 | 275 | **0** | 3/3 | 156 |
| 4 | 4 | 228 | **0** | 4/4 | 152 |

Because attention is causal, corrupting the span changes the residual at **every position
after it** (100–224 positions). So a naive "all-context" null pool would be full of
**downstream-contaminated** positions — those are *effects* of the corruption, not
independent candidates, and patching them is not a clean control.

But positions **before** the span are provably uncontaminated (0 changed). They are genuine
negative controls: a real evidence→answer bottleneck must route through the span, not through
arbitrary earlier context.

## Fix (ext4c_freeform_qa_pool.py)

- cut search candidates: span tokens (the neck should be inside the evidence) — unchanged.
- **permutation null pool: span tokens + K pre-span uncontaminated control tokens** (verified
  diff ≤ 1e-3 at L). Size-matched random subsets now drawn from this larger pool, so a
  random draw that includes control tokens should rarely rescue+sever → null should drop well
  below cut_found if the located neck is genuinely special.
- Plus a **control-only sanity null** (random subsets from controls only): should ~never
  qualify; if it does, the corruption leaked upstream.

## Expectation

If the fix works, on real free-form QA we should see cut_found high, narrow high (already
shown in Ext-4b: ~1.4-token neck), AND null_enlarged << cut_found with null_control_only ≈ 0
— re-establishing the neck's statistical specialness on real text, which Ext-4b could not show.
If null_enlarged stays high even with controls in the pool, THAT would be a real limitation
(the span is so dominant that any single span token suffices), reported honestly.
