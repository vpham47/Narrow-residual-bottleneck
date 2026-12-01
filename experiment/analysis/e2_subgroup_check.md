# E2 subgroup check: is the -0.24/doubling Qwen2.5 slope uniform across the ladder?

Row-level table: not persisted as a standalone file anywhere in the repo. It is assembled
on the fly by `qwen_ladder_extended_fe.py` / `ladder_fe_lib.load_cells()` by concatenating,
per scale x pack cell, the frozen ranks-1-60 CSVs (`phase2_qwen_instruct_*_cases.csv`,
`phase3_qwen_instruct_14b_*_cases.csv`) with the ranks-61-120 CSVs
(`phase2ext_qwen_instruct_*_cases.csv`), filtering to `valid_case & cut_found`, and keeping
`prompt_id, scale, pos_min_cut_size`. Root file `e2_qwen_ladder_extended_fe.md` (951 rows /
390 matched prompts) reflects this combined table with all 8 `phase2ext_*` cells present.
5 of those 8 `phase2ext_*` cells were not in the frozen `experiment/custom_outputs/` at
analysis time (only 14B pack_a/b and 7B pack_b were); they were reconstructed from the data
supplied with the task into a scratch directory and combined with the frozen ranks-1-60
files (read-only) to rerun the regression -- the frozen dir itself was not modified.

Spec refit: `cut_size ~ log2(scale) + prompt fixed effects`, prompt-clustered SE
(same estimator as `ladder_fe_lib.within_prompt_fe`, used by all four ladder scripts).

## Sanity gate (full ladder, all 4 Qwen2.5 scales: 1.5B/3B/7B/14B)

```
beta_per_doubling = -0.2429
cluster_robust_se = 0.0791
t = -3.070, p = 0.002294
dof_clusters = 389, n_matched_prompts = 390, n_obs = 951
```

**Gate passed** -- matches the target (beta=-0.24, SE~0.079, 390 clusters) exactly.

## Subgroup refits (same spec, prompts require >=2 rows within the subset)

| subset | scales | beta/doubling | SE | t | p | n_obs | clusters | narrowing | widening | tied |
|---|---|---|---|---|---|---|---|---|---|---|
| FULL | 1.5/3/7/14B | -0.2429 | 0.0791 | -3.070 | 0.002294 | 951 | 390 | 157 | 115 | 483 |
| A | 3/7/14B | -0.0884 | 0.0749 | -1.181 | 0.238442 | 884 | 386 | 96 | 82 | 432 |
| B | 7/14B | -0.1412 | 0.1076 | -1.313 | 0.190172 | 708 | 354 | 29 | 13 | 312 |
| C | 1.5/3B | -0.9063 | 0.4075 | -2.224 | 0.033568 | 64 | 32 | 14 | 6 | 12 |

## Verdict

**The -0.24/doubling slope is not uniform across the ladder -- it is concentrated at the
low end.** Dropping only the smallest model (subset A, 3B/7B/14B) collapses the estimate
by >60% (-0.088 vs -0.244) and kills significance (p=0.24). The pairwise sign-rate tells
the same story: narrowing-vs-widening pairs go from 157:115 (full) to 96:82 (A) to 29:13
(B) -- the overwhelming majority of 7B-vs-14B pairs (312/354 = 88%) are *tied*, i.e. the
cut size literally does not change between those two scales for most prompts.

Subset C (1.5B/3B only, 32 clusters) is the outlier in the other direction: beta=-0.91,
nearly 4x the full-ladder slope, still significant at p=0.034 despite the tiny cluster
count -- consistent with almost all of the "narrowing with scale" signal in the paper's
headline number coming from the 1.5B->3B jump specifically, not from a smooth log-linear
trend across the whole ladder.

**B (7B/14B) is flat, not just noisy** -- but call it "flat with a wide, mildly negative
CI," not "no effect established." Its point estimate (-0.141) is directionally consistent
with the full-ladder slope and with a plausible reading where the scaling effect saturates
above 7B; the 95% CI (~-0.35 to +0.07) neither confirms nor rules out a real but smaller
effect at the top of the ladder. Note B is *not* underpowered in the classical small-n
sense (354 clusters, 708 obs is a large sample) -- the wide SE comes from weak identifying
variation: only one scale-doubling per prompt, and 88% of prompts show literally zero
change in cut size between 7B and 14B. A wide CI here should be read as "the top of the
ladder offers little signal to estimate a slope from," not as evidence the effect is
exactly zero.

**Bottom line:** report the paper's headline -0.24 as an average dominated by the
1.5B->3B transition, not as a uniform log-linear scaling law holding evenly from 1.5B to
14B. If the claim is meant to generalize to "larger models keep narrowing," subsets A and
B do not support that on their own (both p>0.19); if the claim is scoped to "some
narrowing happens somewhere in this range," the full-ladder result and subset C support it
strongly.
