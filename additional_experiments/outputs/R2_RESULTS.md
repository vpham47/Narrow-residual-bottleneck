# Mean ablation and changed-position nulls: results

## Experiment 1: required pathway or override? Mean ablation at the cut

Cuts: held-out run at the paper's layer. Neutral mean = average layer-L state at the cut over fillings balanced over both selector states and all six answers (clean answer included at 1/6). Override predicts the clean answer survives; a required pathway predicts it collapses. Chance p(clean) over six labels = 0.167.

### r2exp1_gemma2_it_9b_pack_a

cases with a cut: 57; analysed: 57 (skipped 0); cut still passes the paper's dual test on recompute: 0.930 [0.833, 0.972] (53/57)
fillings used per mean: neutral 24.0, same-answer 24.0; clean-answer share in the neutral mean 0.167 (exact balance = 1/6 = 0.167)
mean shift of the patched state at the cut (L2): scrub 151.8, neutral mean 88.1, same-answer mean 71.0

| patch in the clean run | answer flips (argmax != clean) | removal pass (flip and drop >= 0.8) | normalized drop of p(clean) | p(clean) after | argmax = corrupted run's answer |
|---|---|---|---|---|---|
| cut, corrupted state (paper's ablation) | 1.000 [0.937, 1.000] (57/57) | 1.000 [0.937, 1.000] (57/57) | 1.014 [0.998, 1.042] | 0.005 [0.003, 0.006] | 0.316 [0.210, 0.445] (18/57) |
| **cut, neutral mean (no competing answer)** | 0.789 [0.667, 0.875] (45/57) | 0.702 [0.573, 0.805] (40/57) | 0.811 [0.734, 0.886] | 0.199 [0.125, 0.277] | 0.105 [0.049, 0.211] (6/57) |
| cut, same-answer mean (control) | 0.175 [0.098, 0.294] (10/57) | 0.105 [0.049, 0.211] (6/57) | 0.184 [0.102, 0.277] | 0.790 [0.699, 0.871] | 0.018 [0.003, 0.093] (1/57) |
| other same-size varying sets, neutral mean (per-case mean over sets) | 0.350 [0.260, 0.440] | 0.280 [0.200, 0.360] | 0.344 [0.273, 0.418] | - | - |
| complement (all other varying pool positions), neutral mean | 0.000 [0.000, 0.069] (0/52) | 0.000 [0.000, 0.069] (0/52) | -0.036 [-0.071, -0.012] | 0.978 [0.968, 0.985] | 0.019 [0.003, 0.101] (1/52) |

other varying sets per case: 1.9 on average; cases where ANY other same-size varying set also achieves removal: 0.500 [0.366, 0.634] (25/50)

### r2exp1_qwen_instruct_14b_pack_a

cases with a cut: 60; analysed: 60 (skipped 0); cut still passes the paper's dual test on recompute: 1.000 [0.940, 1.000] (60/60)
fillings used per mean: neutral 24.0, same-answer 24.0; clean-answer share in the neutral mean 0.167 (exact balance = 1/6 = 0.167)
mean shift of the patched state at the cut (L2): scrub 58.2, neutral mean 33.7, same-answer mean 26.5

| patch in the clean run | answer flips (argmax != clean) | removal pass (flip and drop >= 0.8) | normalized drop of p(clean) | p(clean) after | argmax = corrupted run's answer |
|---|---|---|---|---|---|
| cut, corrupted state (paper's ablation) | 1.000 [0.940, 1.000] (60/60) | 1.000 [0.940, 1.000] (60/60) | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.017 [0.003, 0.089] (1/60) |
| **cut, neutral mean (no competing answer)** | 0.933 [0.841, 0.974] (56/60) | 0.900 [0.799, 0.953] (54/60) | 0.915 [0.855, 0.967] | 0.085 [0.033, 0.145] | 0.050 [0.017, 0.137] (3/60) |
| cut, same-answer mean (control) | 0.333 [0.227, 0.459] (20/60) | 0.250 [0.158, 0.372] (15/60) | 0.342 [0.236, 0.454] | 0.658 [0.546, 0.764] | 0.000 [0.000, 0.060] (0/60) |
| other same-size varying sets, neutral mean (per-case mean over sets) | 0.425 [0.367, 0.475] | 0.392 [0.333, 0.450] | 0.431 [0.379, 0.481] | - | - |
| complement (all other varying pool positions), neutral mean | 0.000 [0.000, 0.060] (0/60) | 0.000 [0.000, 0.060] (0/60) | -0.000 [-0.000, 0.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.060] (0/60) |

other varying sets per case: 2.0 on average; cases where ANY other same-size varying set also achieves removal: 0.767 [0.646, 0.856] (46/60)

### r2exp1_qwen_instruct_7b_pack_a

cases with a cut: 60; analysed: 60 (skipped 0); cut still passes the paper's dual test on recompute: 1.000 [0.940, 1.000] (60/60)
fillings used per mean: neutral 24.0, same-answer 24.0; clean-answer share in the neutral mean 0.167 (exact balance = 1/6 = 0.167)
mean shift of the patched state at the cut (L2): scrub 34.1, neutral mean 20.0, same-answer mean 16.0

| patch in the clean run | answer flips (argmax != clean) | removal pass (flip and drop >= 0.8) | normalized drop of p(clean) | p(clean) after | argmax = corrupted run's answer |
|---|---|---|---|---|---|
| cut, corrupted state (paper's ablation) | 1.000 [0.940, 1.000] (60/60) | 1.000 [0.940, 1.000] (60/60) | 1.045 [1.000, 1.136] | 0.000 [0.000, 0.000] | 0.083 [0.036, 0.181] (5/60) |
| **cut, neutral mean (no competing answer)** | 0.767 [0.646, 0.856] (46/60) | 0.750 [0.628, 0.842] (45/60) | 0.819 [0.734, 0.907] | 0.199 [0.114, 0.283] | 0.067 [0.026, 0.159] (4/60) |
| cut, same-answer mean (control) | 0.467 [0.346, 0.591] (28/60) | 0.450 [0.331, 0.575] (27/60) | 0.458 [0.332, 0.581] | 0.541 [0.418, 0.667] | 0.017 [0.003, 0.089] (1/60) |
| other same-size varying sets, neutral mean (per-case mean over sets) | 0.442 [0.337, 0.548] | 0.404 [0.308, 0.500] | 0.459 [0.372, 0.549] | - | - |
| complement (all other varying pool positions), neutral mean | 0.000 [0.000, 0.065] (0/55) | 0.000 [0.000, 0.065] (0/55) | -0.002 [-0.004, -0.000] | 1.000 [0.999, 1.000] | 0.018 [0.003, 0.096] (1/55) |

other varying sets per case: 2.0 on average; cases where ANY other same-size varying set also achieves removal: 0.635 [0.499, 0.752] (33/52)

### r2exp1_qwen_instruct_7b_pack_b

cases with a cut: 60; analysed: 60 (skipped 0); cut still passes the paper's dual test on recompute: 0.983 [0.911, 0.997] (59/60)
fillings used per mean: neutral 24.0, same-answer 24.0; clean-answer share in the neutral mean 0.167 (exact balance = 1/6 = 0.167)
mean shift of the patched state at the cut (L2): scrub 35.2, neutral mean 20.6, same-answer mean 16.5

| patch in the clean run | answer flips (argmax != clean) | removal pass (flip and drop >= 0.8) | normalized drop of p(clean) | p(clean) after | argmax = corrupted run's answer |
|---|---|---|---|---|---|
| cut, corrupted state (paper's ablation) | 1.000 [0.940, 1.000] (60/60) | 1.000 [0.940, 1.000] (60/60) | 1.000 [0.999, 1.000] | 0.000 [0.000, 0.001] | 0.133 [0.069, 0.242] (8/60) |
| **cut, neutral mean (no competing answer)** | 0.900 [0.799, 0.953] (54/60) | 0.850 [0.739, 0.919] (51/60) | 0.881 [0.809, 0.944] | 0.112 [0.055, 0.178] | 0.067 [0.026, 0.159] (4/60) |
| cut, same-answer mean (control) | 0.400 [0.286, 0.526] (24/60) | 0.333 [0.227, 0.459] (20/60) | 0.370 [0.258, 0.494] | 0.621 [0.500, 0.729] | 0.000 [0.000, 0.060] (0/60) |
| other same-size varying sets, neutral mean (per-case mean over sets) | 0.462 [0.396, 0.519] | 0.377 [0.311, 0.434] | 0.441 [0.395, 0.489] | - | - |
| complement (all other varying pool positions), neutral mean | 0.000 [0.000, 0.068] (0/53) | 0.000 [0.000, 0.068] (0/53) | -0.018 [-0.049, -0.001] | 0.999 [0.998, 1.000] | 0.000 [0.000, 0.068] (0/53) |

other varying sets per case: 2.0 on average; cases where ANY other same-size varying set also achieves removal: 0.736 [0.604, 0.836] (39/53)

### POOLED

cases with a cut: 237; analysed: 237 (skipped 0); cut still passes the paper's dual test on recompute: 0.979 [0.952, 0.991] (232/237)
fillings used per mean: neutral 24.0, same-answer 24.0; clean-answer share in the neutral mean 0.167 (exact balance = 1/6 = 0.167)
mean shift of the patched state at the cut (L2): scrub 68.8, neutral mean 40.0, same-answer mean 32.0

| patch in the clean run | answer flips (argmax != clean) | removal pass (flip and drop >= 0.8) | normalized drop of p(clean) | p(clean) after | argmax = corrupted run's answer |
|---|---|---|---|---|---|
| cut, corrupted state (paper's ablation) | 1.000 [0.984, 1.000] (237/237) | 1.000 [0.984, 1.000] (237/237) | 1.015 [1.000, 1.042] | 0.001 [0.001, 0.002] | 0.135 [0.097, 0.184] (32/237) |
| **cut, neutral mean (no competing answer)** | 0.848 [0.797, 0.888] (201/237) | 0.802 [0.746, 0.847] (190/237) | 0.857 [0.817, 0.892] | 0.148 [0.115, 0.187] | 0.072 [0.045, 0.112] (17/237) |
| cut, same-answer mean (control) | 0.346 [0.288, 0.409] (82/237) | 0.287 [0.233, 0.348] (68/237) | 0.340 [0.284, 0.395] | 0.651 [0.596, 0.706] | 0.008 [0.002, 0.030] (2/237) |
| other same-size varying sets, neutral mean (per-case mean over sets) | 0.421 [0.381, 0.460] | 0.365 [0.328, 0.402] | 0.420 [0.388, 0.454] | - | - |
| complement (all other varying pool positions), neutral mean | 0.000 [0.000, 0.017] (0/220) | 0.000 [0.000, 0.017] (0/220) | -0.013 [-0.025, -0.005] | 0.994 [0.992, 0.996] | 0.009 [0.002, 0.033] (2/220) |

other varying sets per case: 2.0 on average; cases where ANY other same-size varying set also achieves removal: 0.665 [0.600, 0.725] (143/215)

## Experiment 2: real-data controls from positions the corruption changes

### r2exp2_gsm8k_qwen_instruct_7b

valid 60; cut found 0.517 [0.393, 0.638] (31/60); mean cut size 1.387

Clean vs corrupted layer-L difference by region (L2 norm per position; mean over cases):

| region | mean positions | mean diff | max diff (max over cases) | share of positions changed (> 1e-3) |
|---|---|---|---|---|
| instruction | 15.0 | 0 | 0 | 0.000 |
| pre_span_context | 12.5 | 0 | 0 | 0.000 |
| span | 1.8 | 40.1 | 70.8 | 0.911 |
| post_span_context | 40.4 | 6.64 | 59.6 | 1.000 |
| question_and_prompt | 5.0 | 1.46 | 4.67 | 1.000 |
| final_position | 1.0 | 3.26 | 8.51 | 1.000 |

Size-matched nulls (cases with a cut; per-case pass rate averaged over cases):

| null | cases | mean pool size | mean diff in pool | pass rate | cases with any pass | mean restore | mean ablate |
|---|---|---|---|---|---|---|---|
| span + changed post-span context (corrected enlarged null) | 31 | 43.6 | 8 | 0.029 [0.010, 0.053] | 0.290 [0.161, 0.466] (9/31) | 0.044 | 0.065 |
| changed post-span context only | 31 | 41.8 | 5.67 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.110] (0/31) | 0.001 | -0.009 |
| changed, nearest positions after the span (hardest) | 31 | 9.5 | 8.81 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.110] (0/31) | 0.002 | -0.011 |
| paper's control-only null (pre-span, unchanged), reproduced | 31 | 14.3 | 0 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.110] (0/31) | 0.000 | 0.000 |

### r2exp2_hotpot_olmo2_it_13b

valid 50; cut found 0.440 [0.312, 0.577] (22/50); mean cut size 1.727

Clean vs corrupted layer-L difference by region (L2 norm per position; mean over cases):

| region | mean positions | mean diff | max diff (max over cases) | share of positions changed (> 1e-3) |
|---|---|---|---|---|
| instruction | 17.0 | 0 | 0 | 0.000 |
| pre_span_context | 522.5 | 0 | 0 | 0.000 |
| span | 3.1 | 27.2 | 40.3 | 1.000 |
| post_span_context | 692.8 | 1.51 | 45 | 1.000 |
| question_and_prompt | 23.9 | 2.23 | 19.5 | 1.000 |
| final_position | 1.0 | 3.41 | 6.91 | 1.000 |

Size-matched nulls (cases with a cut; per-case pass rate averaged over cases):

| null | cases | mean pool size | mean diff in pool | pass rate | cases with any pass | mean restore | mean ablate |
|---|---|---|---|---|---|---|---|
| span + changed post-span context (corrected enlarged null) | 22 | 697.6 | 1.48 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.149] (0/22) | 0.002 | 0.005 |
| changed post-span context only | 22 | 694.4 | 1.25 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.149] (0/22) | 0.001 | 0.002 |
| changed, nearest positions after the span (hardest) | 22 | 10.0 | 11.3 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.149] (0/22) | 0.003 | 0.005 |
| paper's control-only null (pre-span, unchanged), reproduced | 22 | 507.3 | 0 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.149] (0/22) | 0.000 | 0.000 |

### r2exp2_hotpot_qwen_instruct_7b

valid 60; cut found 0.750 [0.628, 0.842] (45/60); mean cut size 1.378

Clean vs corrupted layer-L difference by region (L2 norm per position; mean over cases):

| region | mean positions | mean diff | max diff (max over cases) | share of positions changed (> 1e-3) |
|---|---|---|---|---|
| instruction | 17.0 | 0 | 0 | 0.000 |
| pre_span_context | 649.4 | 0 | 0 | 0.000 |
| span | 2.9 | 74.1 | 99.4 | 1.000 |
| post_span_context | 658.4 | 3.52 | 78.1 | 1.000 |
| question_and_prompt | 25.1 | 2.53 | 49.9 | 1.000 |
| final_position | 1.0 | 0.906 | 3.95 | 1.000 |

Size-matched nulls (cases with a cut; per-case pass rate averaged over cases):

| null | cases | mean pool size | mean diff in pool | pass rate | cases with any pass | mean restore | mean ablate |
|---|---|---|---|---|---|---|---|
| span + changed post-span context (corrected enlarged null) | 45 | 653.4 | 4.45 | 0.006 [0.001, 0.012] | 0.089 [0.035, 0.207] (4/45) | 0.004 | 0.009 |
| changed post-span context only | 45 | 650.4 | 3.29 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.079] (0/45) | -0.003 | -0.000 |
| changed, nearest positions after the span (hardest) | 45 | 10.0 | 20.6 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.079] (0/45) | -0.002 | 0.003 |
| paper's control-only null (pre-span, unchanged), reproduced | 44 | 682.0 | 0 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.080] (0/44) | 0.000 | 0.000 |

### r2exp2_squad_gemma2_it_9b

valid 80; cut found 0.562 [0.453, 0.666] (45/80); mean cut size 1.422

Clean vs corrupted layer-L difference by region (L2 norm per position; mean over cases):

| region | mean positions | mean diff | max diff (max over cases) | share of positions changed (> 1e-3) |
|---|---|---|---|---|
| instruction | 16.9 | 0 | 0 | 0.000 |
| pre_span_context | 80.5 | 0 | 0 | 0.000 |
| span | 2.3 | 204 | 815 | 1.000 |
| post_span_context | 84.3 | 54.3 | 610 | 1.000 |
| question_and_prompt | 18.9 | 36.4 | 143 | 1.000 |
| final_position | 1.0 | 26.3 | 59.6 | 1.000 |

Size-matched nulls (cases with a cut; per-case pass rate averaged over cases):

| null | cases | mean pool size | mean diff in pool | pass rate | cases with any pass | mean restore | mean ablate |
|---|---|---|---|---|---|---|---|
| span + changed post-span context (corrected enlarged null) | 45 | 78.9 | 58.1 | 0.016 [0.004, 0.034] | 0.156 [0.077, 0.288] (7/45) | 0.024 | 0.033 |
| changed post-span context only | 45 | 76.5 | 49.6 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.079] (0/45) | 0.002 | 0.002 |
| changed, nearest positions after the span (hardest) | 45 | 9.6 | 86.2 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.079] (0/45) | 0.004 | 0.001 |
| paper's control-only null (pre-span, unchanged), reproduced | 45 | 86.2 | 0 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.079] (0/45) | 0.000 | 0.000 |

### r2exp2_squad_qwen_instruct_7b

valid 80; cut found 0.887 [0.800, 0.940] (71/80); mean cut size 1.408

Clean vs corrupted layer-L difference by region (L2 norm per position; mean over cases):

| region | mean positions | mean diff | max diff (max over cases) | share of positions changed (> 1e-3) |
|---|---|---|---|---|
| instruction | 17.0 | 0 | 0 | 0.000 |
| pre_span_context | 68.8 | 0 | 0 | 0.000 |
| span | 2.5 | 74.8 | 107 | 1.000 |
| post_span_context | 100.0 | 10.2 | 72.9 | 1.000 |
| question_and_prompt | 16.5 | 4.34 | 27.8 | 1.000 |
| final_position | 1.0 | 1.43 | 3.79 | 1.000 |

Size-matched nulls (cases with a cut; per-case pass rate averaged over cases):

| null | cases | mean pool size | mean diff in pool | pass rate | cases with any pass | mean restore | mean ablate |
|---|---|---|---|---|---|---|---|
| span + changed post-span context (corrected enlarged null) | 71 | 99.9 | 14.8 | 0.029 [0.013, 0.051] | 0.225 [0.144, 0.335] (16/71) | 0.039 | 0.047 |
| changed post-span context only | 70 | 98.8 | 10.1 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.052] (0/70) | 0.001 | -0.002 |
| changed, nearest positions after the span (hardest) | 70 | 9.6 | 23.9 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.052] (0/70) | 0.003 | -0.003 |
| paper's control-only null (pre-span, unchanged), reproduced | 69 | 69.2 | 0 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.053] (0/69) | 0.000 | 0.000 |

### Compact table

| cell | n | cut found | null: span + changed context | null: changed context | null: nearest changed | old control-only |
|---|---|---|---|---|---|---|
| r2exp2_gsm8k_qwen_instruct_7b | 60 | 0.517 | 0.029 | 0.000 | 0.000 | 0.000 |
| r2exp2_hotpot_olmo2_it_13b | 50 | 0.440 | 0.000 | 0.000 | 0.000 | 0.000 |
| r2exp2_hotpot_qwen_instruct_7b | 60 | 0.750 | 0.006 | 0.000 | 0.000 | 0.000 |
| r2exp2_squad_gemma2_it_9b | 80 | 0.562 | 0.016 | 0.000 | 0.000 | 0.000 |
| r2exp2_squad_qwen_instruct_7b | 80 | 0.887 | 0.029 | 0.000 | 0.000 | 0.000 |
