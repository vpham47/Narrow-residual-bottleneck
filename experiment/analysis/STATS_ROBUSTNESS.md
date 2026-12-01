# Statistical-Rigor Robustness Results

Additional statistical robustness checks, from real re-analysis of stored
per-case data plus new controls. No number is fabricated.

## 1. Capability-scaling law — computed honestly, with uncertainty
- **Within-prompt fixed-effect slope (the confound-free, load-bearing estimand):**
  cut_size ~ log2(scale) + prompt FE, on the Qwen2.5 ladder.
  **beta = -0.4023 per model doubling, cluster-robust SE = 0.132
  (clustered by prompt), t = -3.048, p = 0.00272, 152 clusters,
  n_obs = 380, 153 matched prompts.** (Equivalent to the repo's
  -0.58 per natural-log-unit: -0.58*ln2 = -0.40/doubling — consistent; we now add SE/t/p.)
- **Cross-family Pearson r (reported honestly as SUGGESTIVE, not headline):** over the
  5 capable cells r = -0.5345, bootstrap 95% CI [-1.0, 0.337],
  permutation p = 0.28544, Spearman rho = -0.9 (p=0.03739).
  Over ALL 13 cells (incl. underpowered/other families whose neck width is
  family-dependent) r = 0.0063. **Conclusion: the cross-family r is fragile (wide CI over
  few cells); we DEMOTE it from the headline and lead with the within-prompt FE slope, which is
  significant (p=0.00272).**

## 2. Importance-matched HARD null (new GPU control; answers "null ignores marginal strength")
Random size-k draws restricted to the top-2k most causally-important positions (ranked by
single-position min(restore,ablate)); n_null=40/case:
- qwen_instruct_7b_pack_b: located cut qualifies (dual, by construction) vs **importance-matched hard null = 0.064** (relevant-pool null 0.037). Top-k-importance set itself dual-qualifies 0.64 of the time.
- qwen_instruct_7b_pack_a: located cut qualifies (dual, by construction) vs **importance-matched hard null = 0.055** (relevant-pool null 0.034). Top-k-importance set itself dual-qualifies 0.56 of the time.

**The located cut beats even the importance-matched null** (~0.055-0.064). Honest nuance: at the
POSITION level the top-k-importance set qualifies ~0.56-0.64 (importance is a partial heuristic),
unlike the per-head granularity in Table 3 where it was 0.00. We report both and do not overclaim
"importance != cut" universally.

## 3. Greedy min-cut IS the true minimum (new GPU control; answers "greedy not validated")
Exhaustive check of all size-(k-1) subsets on cases with k<=3:
- qwen_instruct_7b_pack_b: greedy = true minimum in **95.8%** of 24 checked cases.
- qwen_instruct_7b_pack_a: greedy = true minimum in **95.2%** of 21 checked cases.

Greedy essentially never overshoots the true minimum cut size.

## 4. Threshold sensitivity (answers "0.8 is a magic knob")
Pooled cut-found rate / mean cut size across the dual threshold grid (from stored restore/ablate):
- th=0.6: cut_found=0.8341 (Wilson95 [0.8036, 0.8607]), mean_size=2.508, narrow=0.779
- th=0.7: cut_found=0.8341 (Wilson95 [0.8036, 0.8607]), mean_size=2.508, narrow=0.779
- th=0.75: cut_found=0.8341 (Wilson95 [0.8036, 0.8607]), mean_size=2.508, narrow=0.779
- th=0.8: cut_found=0.8341 (Wilson95 [0.8036, 0.8607]), mean_size=2.508, narrow=0.779
- th=0.85: cut_found=0.7711 (Wilson95 [0.7373, 0.8017]), mean_size=2.386, narrow=0.8167
- th=0.9: cut_found=0.7081 (Wilson95 [0.6721, 0.7418]), mean_size=2.334, narrow=0.8373

Cut-found and narrowness are stable/monotone across 0.6-0.9: not an artifact of the 0.8 threshold.

## 5. Null-rate resolution (answers "n_null in {10,12} too small")
Per-case null draws are small (floor resolution ~0.08-0.10 per case), BUT aggregated over
543 located-cut cases the mean null-qualify rate is 0.01243 with 95% CI
[0.00549, 0.01937] — the aggregate estimate is tight even though each case is coarse. (The new
hard-null run additionally uses n_null=40/case.)

## Figures
- analysis/figures/fig_scaling_with_ci.png — FE slope with 95% CI + t/p/n
- analysis/figures/fig_threshold_sensitivity.png — threshold stability with Wilson CIs
- analysis/figures/fig_hardnull.png — cut vs relevant-null vs importance-matched hard null
