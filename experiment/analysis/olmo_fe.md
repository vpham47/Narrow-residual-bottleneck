# E2 - OLMo2 Fourth Scaling Ladder (distillation-hypothesis test)

Scales available: []B. Missing cells: ['olmoladder_olmo2_it_7b_pack_a_cases.csv', 'olmoladder_olmo2_it_7b_pack_b_cases.csv', 'olmoladder_olmo2_it_13b_pack_a_cases.csv', 'olmoladder_olmo2_it_13b_pack_b_cases.csv'].

Tests whether the capability-scaling law (claim 4) depends on training methodology: Qwen2.5 (independently pretrained per size, law replicates) vs. Gemma2 and Llama3.x (smaller checkpoints distilled/pruned from a fixed larger teacher, law does not replicate / reverses). OLMo2 is independently pretrained at every size with no cross-size distillation (Allen AI's explicit design principle) -- a third test of whether TRAINING METHOD, not family identity, is the real moderator.

## Within-prompt fixed effect: cut_size ~ log2(scale) + prompt FE

```
{
  "note": "no cells available yet"
}
```

## Naive (NOT confound-free) per-scale mean cut size

```
{}
```

## Reference estimands

```
{
  "Qwen2.5 (independent)": {
    "beta_per_doubling": -0.4023,
    "cluster_robust_se": 0.132,
    "t": -3.048,
    "p_value": 0.00272,
    "n_obs": 380,
    "n_matched_prompts": 153
  },
  "Gemma2 (2B/9B distilled from 27B teacher)": {
    "beta_per_doubling": 0.2912,
    "p_value": 0.07805
  },
  "Llama3.x (1B/3B pruned+distilled from 3.1-8B/70B teacher)": {
    "beta_per_doubling": 0.5785,
    "p_value": 0.003261
  }
}
```

## Verdict

_Not enough data yet -- run run_e2_olmo.sh._

## Hypothesis check

_Not enough data yet._
