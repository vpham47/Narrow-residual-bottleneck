# E2 - Gemma2 Second Scaling Ladder (within-prompt fixed effect)

Scales available: [2.0, 9.0]B. Missing cells: ['gemladder_gemma2_it_27b_pack_a_cases.csv', 'gemladder_gemma2_it_27b_pack_b_cases.csv'].

## Within-prompt fixed effect: cut_size ~ log2(scale) + prompt FE

```
{
  "beta_per_doubling": 0.384,
  "cluster_robust_se": 0.1779,
  "t": 2.159,
  "p_value": 0.053804,
  "dof_clusters": 11,
  "n_matched_prompts": 12,
  "n_obs": 24,
  "matched_pair_sign_rate": {
    "n_pairs": 12,
    "narrowing_pairs": 1,
    "widening_pairs": 7,
    "tied_pairs": 4,
    "narrowing_rate": 0.0833
  }
}
```

## Naive (NOT confound-free) per-scale mean cut size

_Caveat: the Qwen ladder's naive cross-scale mean looked non-monotone and was diagnosed as a weak-model selection artifact, not a real effect -- see analysis/qwen_ladder_artifact_investigation.md. The within-prompt FE above, not this table, is the load-bearing estimate._

```
{
  "2.0": 2.147,
  "9.0": 2.819
}
```

## Verdict

Gemma2 within-prompt FE slope = 0.384/doubling (SE=0.1779, t=2.159, p=0.053804, n_obs=24, n_clusters=12), matched-pair narrowing rate = 0.0833. Qwen2.5 reference: -0.4023/doubling (p=0.00272). SIGN FLIPS vs Qwen2.5, NOT significant at p<0.05 -> the capability-scaling law DOES NOT (yet) CLEANLY REPLICATE in this family with the cells currently available ([2.0, 9.0]B).
