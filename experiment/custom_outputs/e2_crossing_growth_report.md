# E2 crossing-slope report: qwen_instruct_3b vs qwen_instruct_7b
Cell files used: `[('phase2', 'qwen_instruct_3b', 'pack_a'), ('phase2ext', 'qwen_instruct_3b', 'pack_a'), ('phase2', 'qwen_instruct_3b', 'pack_b'), ('phase2ext', 'qwen_instruct_3b', 'pack_b'), ('phase2', 'qwen_instruct_7b', 'pack_a'), ('phase2ext', 'qwen_instruct_7b', 'pack_a'), ('phase2', 'qwen_instruct_7b', 'pack_b'), ('phase2ext', 'qwen_instruct_7b', 'pack_b')]`

## Matched-pair count
- Achieved: **144**
- Target (>= 100) met: **True**

## Crossing slope: baseline (ranks 1-120) vs current pool vs difficulty-controlled
| fit | beta/doubling | cluster SE | t | p | n_obs | n_clusters | narrow | widen | tied |
|---|---|---|---|---|---|---|---|---|---|
| Baseline (ranks 1-120) | -0.1023 | 0.1254 | -0.816 | 0.416116 | 288 | 144 | 37 | 38 | 69 |
| Current pool (raw) | -0.1023 | 0.1254 | -0.816 | 0.416116 | 288 | 144 | 37 | 38 | 69 |
| Difficulty-controlled (harm) | 0.2005 | 0.2234 | 0.898 | 0.370912 | 288 | 144 | 37 | 38 | 69 |
| Bonus: balanced panel (Qwen 4-scale ladder, existing data, unrelated to this pair) | -0.0395 | 0.1333 | -0.296 | 0.770024 | 92 | 23 | 30 | 41 | 67 |

## Selection check: cut_size ~ harm per scale
| scale | beta | se | t | p | n |
|---|---|---|---|---|---|
| 3.0 | -0.9499 | 0.4761 | -1.995 | 0.047458 | 190 |
| 7.0 | -2.0958 | 1.5391 | -1.362 | 0.173999 | 440 |

## Per-scale attempted / admissible / clean accuracy
| scale | n_attempted | n_admissible | admission_rate | clean_accuracy | mean_Delta(x) |
|---|---|---|---|---|---|
| 3.0 | 924 | 282 | 0.3052 | 0.3701 | 0.1909 |
| 7.0 | 790 | 440 | 0.557 | 0.8456 | 0.5355 |

## Per-cell (scale/pack): cut-found rate, mean cut size, null rates
| scale/pack | n_valid | cut_found_rate | mean_cut_size | n_found (backs null rates below) | null_relevant_qualify_rate | null_qualify_rate |
|---|---|---|---|---|---|---|
| 3.0/pack_a | 144 | 0.6111 | 2.3068 | 88 | 0.0085 | 0.0009 |
| 3.0/pack_b | 138 | 0.7391 | 2.2647 | 102 | 0.0025 | 0.0008 |
| 7.0/pack_a | 220 | 1.0 | 2.3455 | 220 | 0.0114 | 0.0 |
| 7.0/pack_b | 220 | 1.0 | 2.3727 | 220 | 0.0197 | 0.0011 |
