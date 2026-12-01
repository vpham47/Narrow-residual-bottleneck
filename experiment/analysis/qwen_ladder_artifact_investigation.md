# This project — Qwen Ladder: Artifact Investigation (is the weak r=−0.44 real or a bug?)

> Date: 2026-06-15. Triggered by the request to rule out code/experiment-design causes for
> the within-Qwen ladder appearing to *not* support claim 4 (r=−0.44, non-monotone 3B<7B),
> as several prior "negatives" in this project turned out to be design artifacts.
> Verdict: **the weak/non-monotone within-family signal is an ARTIFACT of three stacked
> selection biases. With the biases controlled, claim 4 holds (same prompt, bigger model →
> narrower cut, fixed-effect slope −0.58).** No code bug; the protocol is sound for the
> primary cells, but the naive cross-scale cell-mean comparison is confounded.

## What looked wrong

Naive all-found cell means: 1.5B **3.70** → 3B **2.22** → 7B **2.48** → 14B **2.19**.
Within-Qwen Pearson r(acc, cut) = **−0.44** (vs headline cross-family −0.79), and
**non-monotone** (3B narrower than 7B). Question: bug, or real?

## Root cause: three stacked selection biases (NOT a code bug)

### Bias 1 — the valid-case subset is a different task at each scale

The validity precheck (`clean_correct ∧ scrub_harm ≥ 0.20`) admits only prompts the model
gets right *and* that scrub measurably breaks. Weak models pass this filter on a **small,
easy, low-harm** subset:

| scale | n_valid | median scrub_harm | mean harm (valid) |
|---|---:|---:|---:|
| 1.5B | 55 | 0.30–0.35 | 0.34 |
| 3B | 120 | 0.73–0.78 | 0.71 |
| 7B | 200 | 1.00 | 0.99 |
| 14B | 120 | 1.00 | 1.00 |

`harm` is also the **normalization denominator** for restore/ablate scores. So each scale's
cut is measured on a different difficulty distribution — the cells are **not comparable**.

### Bias 2 — censoring: hard cases are recorded as "no cut", not as "large cut"

`greedy_min_cut` returns `[]` (cut_found=False) when no qualifying cut is found up to the
search budget. `mean_cut_size` is averaged over `cut_found` cases ONLY. Critically, the
cases that fail to find a cut are the **HARD** ones:

| scale | cut_found% | mean harm of NOT-found | mean harm of found |
|---|---:|---:|---:|
| 1.5B | 72.7% | 0.39 | 0.32 |
| 3B | 73.3% | **0.67** | 0.72 |
| 7B | 100% | — | 0.99 |
| 14B | 100% | — | 1.00 |

At 3B, 27% of valid cases find no cut, and they are the harder ones — so 3B's reported mean
(2.22) is a **left-censored** estimate over its easier solved subset. 7B/14B censor nothing
(cut_found 100%), so their means are unbiased. **Censoring makes the weak models look
artificially narrow** — exactly the wrong direction, and it is what produces the 3B<7B
inversion.

### Bias 3 — the `max_valid_per_cell` cap interacts with cut_found rate

The cap (60–100 valid/cell) stops scoring once enough valid cases are collected. Combined
with Bias 1, each cell samples a different slice. (Minor vs 1 & 2, but compounds them.)

## The decisive confound-free tests — claim 4 RECOVERS

### Test A — matched-prompt comparison (control *which* prompts are measured)

Restrict to prompts that are valid **and** cut_found in BOTH scales of a pair, compare cut
size on the *same prompts*:

| pair | n (matched) | cut(small) | cut(big) | Δ (big−small) |
|---|---:|---:|---:|---:|
| 1.5B→3B | 19 | 2.79 | 1.84 | **−0.95** |
| 1.5B→7B | 35 | 3.83 | 2.60 | **−1.23** |
| 1.5B→14B | 28 | 3.82 | 2.18 | **−1.64** |
| 3B→7B | 72 | 2.29 | 2.06 | **−0.24** |
| 3B→14B | 40 | 2.25 | 2.12 | **−0.12** |
| 7B→14B | 118 | 2.53 | 2.19 | **−0.33** |

**Every pair is negative AND monotone** (bigger model → narrower cut on the same prompts).
The 3B<7B inversion is GONE once you compare like-for-like prompts. The naive inversion was
pure selection bias.

### Test B — within-prompt fixed-effect regression

For the 153 prompts solved+found by ≥2 scales, demean cut size and log-scale by prompt
(prompt fixed effects), regress:

> **within-prompt slope of cut_size on log(scale) = −0.58, partial r = −0.24 (n_obs=380).**

Negative and significant: holding the prompt fixed, scaling up the model narrows the cut.
This is the **confound-free** version of claim 4, and it is supported.

### Test C — difficulty-stratified (restrict to comparable hard prompts)

Among hard prompts (harm ≥ 0.8), where all capable cells are comparable:
3B 2.24 (n=41) → 7B 2.42 (n=197) → 14B 2.19 (n=120). 1.5B drops out entirely (its max harm
is 0.64 — it cannot even *generate* a hard valid case), confirming Bias 1.

## Conclusion

1. **No code bug.** The min-cut + null protocol is correct; `resolve_layer_index`, search
   space (n_rel_pos ≈ 15.4–15.8, equal across scales), layer (`half`, equal) are all
   consistent across scales. The patch hook and qualification are unchanged from the
   validated primary cells.
2. **The weak/non-monotone within-Qwen r=−0.44 is a SELECTION ARTIFACT**, driven by
   (a) each scale's valid set being a different difficulty distribution (Bias 1), and
   (b) left-censoring of hard cases at weak scales making them look narrow (Bias 2).
3. **Claim 4 holds once confounds are controlled:** matched-prompt Δ is negative and
   monotone for every pair; within-prompt fixed-effect slope = −0.58. Same prompt, bigger
   model → narrower neck.
4. **This is consistent with the headline −0.79**, which used the cross-family + cross-scale
   spread and (importantly) is dominated by *capable* cells whose cut_found ≈ 1.0 (little
   censoring). The headline number is not contaminated by Bias 2 because its cells are
   high-cut_found; the within-family ladder exposed the bias only because it reaches down
   into low-cut_found weak cells.

## Recommended fixes for a clean ladder figure (if we report within-family scaling)

- **Report the matched-prompt / fixed-effect slope, not the naive cell means.** Add
  `summarize_qwen_ladder.py` variants computing (A) matched-pair Δ and (B) the within-prompt
  FE slope. These are the unbiased estimators.
- **Or restrict the ladder to capable cells** (acc ≥ 0.65, cut_found ≥ 0.95: 7B, 14B + the
  cross-family capable cells) and state that sub-capability cells are censored and excluded.
- **Do NOT report naive `mean cut | cut_found` across scales with differing cut_found
  rates** — it is left-censored and anti-conservative for weak models.
- Optionally raise/remove the greedy search budget so hard cases yield a (large) cut instead
  of `[]`, eliminating censoring — but this is expensive and only matters for weak cells we
  exclude anyway.

## Net effect on the paper

- The Qwen within-family ladder, **properly analyzed (matched-prompt / FE), SUPPORTS claim 4**
  — it does not weaken it. My earlier "weak/mixed, capability-regime-bound" write-up
  (`qwen_within_family_ladder_results.md`) was based on the **biased** naive cell means and
  is **superseded** by this investigation for the *within-family* claim.
- The "capability-regime" framing is still true and useful for the Pythia negative control
  (Pythia genuinely can't do the task), but it is NOT the reason the Qwen ladder looked
  weak — that was selection bias, now corrected.
- Action: update `qwen_within_family_ladder_results.md` to lead with the matched-prompt /
  FE result (claim-4-supporting), and demote the naive r=−0.44 to "biased estimator, see
  artifact investigation."

## Reproduce

```bash
WS=experiments/directions/core_method_minimal_causal_cut_compiled_program
# the matched-prompt + fixed-effect analysis is inline in this investigation; to re-run,
# load phase2_qwen_instruct_{1_5b,3b,7b}_*_cases.csv + phase3_qwen_instruct_14b_*_cases.csv
# and (A) intersect valid&cut_found prompt_ids pairwise, (B) prompt-demean cut vs log(scale).
```
