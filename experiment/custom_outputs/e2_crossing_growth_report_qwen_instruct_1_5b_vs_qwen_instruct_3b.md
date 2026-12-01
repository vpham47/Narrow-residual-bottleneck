# E2 crossing-slope report: qwen_instruct_1_5b vs qwen_instruct_3b
Cell files used: `[('phase2', 'qwen_instruct_1_5b', 'pack_a'), ('phase2ext', 'qwen_instruct_1_5b', 'pack_a'), ('phase2', 'qwen_instruct_1_5b', 'pack_b'), ('phase2ext', 'qwen_instruct_1_5b', 'pack_b'), ('phase2', 'qwen_instruct_3b', 'pack_a'), ('phase2ext', 'qwen_instruct_3b', 'pack_a'), ('phase2', 'qwen_instruct_3b', 'pack_b'), ('phase2ext', 'qwen_instruct_3b', 'pack_b')]`

## Historical sanity gate (1.5B/3B only): PASSED

## Matched-pair count
- Achieved: **32**
- Target (>= 150) met: **False**

## Crossing slope: baseline (ranks 1-120) vs current pool vs difficulty-controlled
| fit | beta/doubling | cluster SE | t | p | n_obs | n_clusters | narrow | widen | tied |
|---|---|---|---|---|---|---|---|---|---|
| Baseline (ranks 1-120) | -0.9063 | 0.4075 | -2.224 | 0.033568 | 64 | 32 | 14 | 6 | 12 |
| Current pool (raw) | -0.9063 | 0.4075 | -2.224 | 0.033568 | 64 | 32 | 14 | 6 | 12 |
| Difficulty-controlled (harm) | -1.8822 | 0.866 | -2.173 | 0.037508 | 64 | 32 | 14 | 6 | 12 |
| Bonus: balanced panel (Qwen 4-scale ladder, existing data, unrelated to this pair) | -0.0395 | 0.1333 | -0.296 | 0.770024 | 92 | 23 | 30 | 41 | 67 |

## Selection check: cut_size ~ harm per scale
| scale | beta | se | t | p | n |
|---|---|---|---|---|---|
| 1.5 | 4.4101 | 3.7557 | 1.174 | 0.244287 | 72 |
| 3.0 | -0.9499 | 0.4761 | -1.995 | 0.047458 | 190 |

## Per-scale attempted / admissible / clean accuracy
| scale | n_attempted | n_admissible | admission_rate | clean_accuracy | mean_Delta(x) |
|---|---|---|---|---|---|
| 1.5 | 960 | 97 | 0.101 | 0.3656 | 0.0694 |
| 3.0 | 924 | 282 | 0.3052 | 0.3701 | 0.1909 |

## Per-cell (scale/pack): cut-found rate, mean cut size, null rates
| scale/pack | n_valid | cut_found_rate | mean_cut_size | n_found (backs null rates below) | null_relevant_qualify_rate | null_qualify_rate |
|---|---|---|---|---|---|---|
| 1.5/pack_a | 53 | 0.8113 | 3.3953 | 43 | 0.0291 | 0.0039 |
| 1.5/pack_b | 44 | 0.6591 | 3.1034 | 29 | 0.0029 | 0.0 |
| 3.0/pack_a | 144 | 0.6111 | 2.3068 | 88 | 0.0085 | 0.0009 |
| 3.0/pack_b | 138 | 0.7391 | 2.2647 | 102 | 0.0025 | 0.0008 |
