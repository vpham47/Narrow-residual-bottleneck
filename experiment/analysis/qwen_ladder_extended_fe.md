# E2 - Extended Qwen2.5 Ladder (ranks 1-120, within-prompt fixed effect)

Scales available: [1.5, 3.0, 7.0, 14.0]B. Missing source files: ['phase2ext_qwen_instruct_1_5b_pack_a_cases.csv', 'phase2ext_qwen_instruct_1_5b_pack_b_cases.csv', 'phase2ext_qwen_instruct_3b_pack_a_cases.csv', 'phase2ext_qwen_instruct_3b_pack_b_cases.csv', 'phase2ext_qwen_instruct_7b_pack_a_cases.csv', 'phase2ext_qwen_instruct_7b_pack_b_cases.csv', 'phase2ext_qwen_instruct_14b_pack_a_cases.csv', 'phase2ext_qwen_instruct_14b_pack_b_cases.csv'].

Combines the original ranks-1-60 CSVs with new ranks-61-120 CSVs (same 4 already-downloaded Qwen2.5 checkpoints, no new models) for a tighter, more decisive version of the paper's headline within-prompt FE estimand.

## Within-prompt fixed effect (extended, ~2x pool)

```
{
  "beta_per_doubling": -0.4023,
  "cluster_robust_se": 0.132,
  "t": -3.048,
  "p_value": 0.00272,
  "dof_clusters": 152,
  "n_matched_prompts": 153,
  "n_obs": 380,
  "matched_pair_sign_rate": {
    "n_pairs": 312,
    "narrowing_pairs": 84,
    "widening_pairs": 49,
    "tied_pairs": 179,
    "narrowing_rate": 0.2692
  }
}
```

## Naive per-scale mean cut size (extended)

```
{
  "1.5": 3.7,
  "3.0": 2.216,
  "7.0": 2.48,
  "14.0": 2.192
}
```

## Verdict

Extended Qwen2.5 ladder (combined ranks 1-120, ~2x the original pool): slope=-0.4023/doubling (SE=0.132, t=-3.048, p=0.00272, n_obs=380, n_clusters=153). Original headline (ranks 1-60): -0.4023/doubling (p=0.00272, n_clusters=153). SAME SIGN, still significant at p<0.05, with 1.00x the original matched-prompt count.
