# Held-out tests, baselines, and layer overlap: results

outputs directory: `additional_experiments/outputs`

## Experiment 1: the cut versus causally identified and attribution-selected sets

### gemma2_it_9b_pack_a

valid 60; cut found 57 (0.950 [0.863, 0.983]); mean size 2.09; cut equals ground truth 37/57 (0.649 [0.519, 0.760]); reproduces the submission's cut on 31/35 cases with a reference

| Selection rule (size matched to the cut) | recovers ground truth | passes dual, selection CF (in-sample) | passes dual, HELD-OUT CFs | steers to the held-out CF's answer | sufficient only | necessary only |
|---|---|---|---|---|---|---|
| Dual cut (ours) | 0.649 | 1.000 | 0.702 [0.605, 0.794] | 0.088 [0.018, 0.158] | 0.00 | 0.00 |
| Activation patching, min(restore, ablate) per position | 0.193 | 0.456 | 0.285 [0.184, 0.390] | 0.018 [0.000, 0.053] | 0.00 | 0.54 |
| Activation patching, restore per position | 0.105 | 0.368 | 0.224 [0.136, 0.316] | 0.070 [0.018, 0.140] | 0.00 | 0.63 |
| Activation patching, ablate per position | 0.632 | 0.860 | 0.675 [0.570, 0.776] | 0.088 [0.018, 0.158] | 0.00 | 0.14 |
| Greedy sufficiency-only search | 0.649 | 1.000 | 0.702 [0.605, 0.794] | 0.088 [0.018, 0.158] | 0.00 | 0.00 |
| Greedy necessity-only search | 0.123 | 0.351 | 0.224 [0.140, 0.316] | 0.018 [0.000, 0.053] | 0.00 | 0.65 |
| Attribution patching (noising) | 0.088 | 0.316 | 0.211 [0.123, 0.307] | 0.316 [0.197, 0.439] | 0.00 | 0.60 |
| Attribution patching (denoising) | 0.281 | 0.474 | 0.390 [0.276, 0.504] | 0.145 [0.057, 0.246] | 0.00 | 0.49 |
| Integrated gradients (counterfactual baseline) | 0.491 | 0.772 | 0.566 [0.447, 0.680] | 0.268 [0.158, 0.386] | 0.00 | 0.19 |
| Gradient x input | 0.070 | 0.105 | 0.088 [0.018, 0.158] | 0.031 [0.000, 0.079] | 0.00 | 0.49 |
| Leave-one-out token swap (input) | 0.649 | 0.877 | 0.667 [0.561, 0.768] | 0.123 [0.035, 0.211] | 0.00 | 0.12 |
| Random, same size (null) | 0.004 (expected by chance) | 0.001 | 0.014 [0.007, 0.023] | 0.008 [0.004, 0.013] | n/a | n/a |
| Ground-truth set (reference) | 1.000 | 0.807 | 0.750 [0.645, 0.851] | 0.000 [0.000, 0.000] | 0.00 | 0.19 |

held-out counterfactuals: 228/228 admissible, over 57 cases. Held-out and steering columns are mean per-case rates with bootstrap 95% CIs.
sanity: inputs_embeds vs input_ids max prob diff (max over cases) 0.0000; IG completeness error (median) 0.244

### qwen_instruct_14b_pack_a

valid 60; cut found 60 (1.000 [0.940, 1.000]); mean size 2.02; cut equals ground truth 59/60 (0.983 [0.911, 0.997]); reproduces the submission's cut on 37/37 cases with a reference

| Selection rule (size matched to the cut) | recovers ground truth | passes dual, selection CF (in-sample) | passes dual, HELD-OUT CFs | steers to the held-out CF's answer | sufficient only | necessary only |
|---|---|---|---|---|---|---|
| Dual cut (ours) | 0.983 | 1.000 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.00 | 0.00 |
| Activation patching, min(restore, ablate) per position | 0.617 | 0.617 | 0.617 [0.500, 0.750] | 0.000 [0.000, 0.000] | 0.00 | 0.38 |
| Activation patching, restore per position | 0.400 | 0.400 | 0.400 [0.283, 0.517] | 0.050 [0.000, 0.117] | 0.00 | 0.58 |
| Activation patching, ablate per position | 0.983 | 1.000 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.00 | 0.00 |
| Greedy sufficiency-only search | 0.817 | 0.833 | 0.833 [0.733, 0.917] | 0.000 [0.000, 0.000] | 0.00 | 0.15 |
| Greedy necessity-only search | 0.150 | 0.150 | 0.150 [0.067, 0.250] | 0.000 [0.000, 0.000] | 0.00 | 0.85 |
| Attribution patching (noising) | 0.283 | 0.283 | 0.283 [0.167, 0.400] | 0.100 [0.033, 0.183] | 0.00 | 0.67 |
| Attribution patching (denoising) | 0.067 | 0.067 | 0.067 [0.017, 0.133] | 0.200 [0.100, 0.300] | 0.00 | 0.73 |
| Integrated gradients (counterfactual baseline) | 0.383 | 0.400 | 0.400 [0.283, 0.533] | 0.446 [0.317, 0.567] | 0.00 | 0.60 |
| Gradient x input | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.00 | 0.77 |
| Leave-one-out token swap (input) | 0.983 | 1.000 | 1.000 [1.000, 1.000] | 0.013 [0.000, 0.037] | 0.00 | 0.00 |
| Random, same size (null) | 0.009 (expected by chance) | 0.001 | 0.008 [0.005, 0.011] | 0.007 [0.005, 0.010] | n/a | n/a |
| Ground-truth set (reference) | 1.000 | 1.000 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.00 | 0.00 |

held-out counterfactuals: 240/240 admissible, over 60 cases. Held-out and steering columns are mean per-case rates with bootstrap 95% CIs.
sanity: inputs_embeds vs input_ids max prob diff (max over cases) 0.0000; IG completeness error (median) 22.008

### qwen_instruct_7b_pack_a

valid 60; cut found 60 (1.000 [0.940, 1.000]); mean size 2.80; cut equals ground truth 49/60 (0.817 [0.701, 0.894]); reproduces the submission's cut on 44/49 cases with a reference

| Selection rule (size matched to the cut) | recovers ground truth | passes dual, selection CF (in-sample) | passes dual, HELD-OUT CFs | steers to the held-out CF's answer | sufficient only | necessary only |
|---|---|---|---|---|---|---|
| Dual cut (ours) | 0.817 | 1.000 | 0.917 [0.854, 0.971] | 0.083 [0.017, 0.150] | 0.00 | 0.00 |
| Activation patching, min(restore, ablate) per position | 0.433 | 0.517 | 0.463 [0.342, 0.588] | 0.067 [0.017, 0.133] | 0.00 | 0.47 |
| Activation patching, restore per position | 0.283 | 0.350 | 0.296 [0.188, 0.408] | 0.133 [0.050, 0.233] | 0.00 | 0.63 |
| Activation patching, ablate per position | 0.850 | 0.950 | 0.925 [0.867, 0.971] | 0.075 [0.017, 0.142] | 0.03 | 0.02 |
| Greedy sufficiency-only search | 0.650 | 0.833 | 0.762 [0.662, 0.858] | 0.108 [0.042, 0.192] | 0.00 | 0.17 |
| Greedy necessity-only search | 0.383 | 0.433 | 0.412 [0.296, 0.537] | 0.083 [0.017, 0.150] | 0.00 | 0.57 |
| Attribution patching (noising) | 0.217 | 0.300 | 0.296 [0.188, 0.408] | 0.171 [0.083, 0.271] | 0.03 | 0.62 |
| Attribution patching (denoising) | 0.067 | 0.117 | 0.133 [0.058, 0.225] | 0.233 [0.133, 0.346] | 0.00 | 0.53 |
| Integrated gradients (counterfactual baseline) | 0.367 | 0.483 | 0.450 [0.329, 0.575] | 0.463 [0.333, 0.583] | 0.02 | 0.50 |
| Gradient x input | 0.033 | 0.067 | 0.075 [0.017, 0.142] | 0.067 [0.017, 0.133] | 0.00 | 0.40 |
| Leave-one-out token swap (input) | 0.850 | 0.950 | 0.921 [0.858, 0.971] | 0.100 [0.033, 0.183] | 0.03 | 0.02 |
| Random, same size (null) | 0.008 (expected by chance) | 0.030 | 0.046 [0.016, 0.089] | 0.051 [0.015, 0.098] | n/a | n/a |
| Ground-truth set (reference) | 1.000 | 0.933 | 0.933 [0.879, 0.979] | 0.000 [0.000, 0.000] | 0.03 | 0.03 |

held-out counterfactuals: 240/240 admissible, over 60 cases. Held-out and steering columns are mean per-case rates with bootstrap 95% CIs.
sanity: inputs_embeds vs input_ids max prob diff (max over cases) 0.0000; IG completeness error (median) 9.326

### qwen_instruct_7b_pack_b

valid 60; cut found 60 (1.000 [0.940, 1.000]); mean size 2.13; cut equals ground truth 52/60 (0.867 [0.758, 0.931]); reproduces the submission's cut on 42/44 cases with a reference

| Selection rule (size matched to the cut) | recovers ground truth | passes dual, selection CF (in-sample) | passes dual, HELD-OUT CFs | steers to the held-out CF's answer | sufficient only | necessary only |
|---|---|---|---|---|---|---|
| Dual cut (ours) | 0.867 | 1.000 | 0.983 [0.963, 1.000] | 0.113 [0.046, 0.200] | 0.00 | 0.00 |
| Activation patching, min(restore, ablate) per position | 0.433 | 0.517 | 0.508 [0.383, 0.633] | 0.113 [0.046, 0.196] | 0.00 | 0.47 |
| Activation patching, restore per position | 0.317 | 0.400 | 0.400 [0.283, 0.533] | 0.179 [0.083, 0.283] | 0.00 | 0.58 |
| Activation patching, ablate per position | 0.867 | 1.000 | 0.983 [0.963, 1.000] | 0.113 [0.033, 0.196] | 0.00 | 0.00 |
| Greedy sufficiency-only search | 0.833 | 0.950 | 0.933 [0.867, 0.983] | 0.113 [0.046, 0.200] | 0.00 | 0.03 |
| Greedy necessity-only search | 0.367 | 0.417 | 0.417 [0.300, 0.550] | 0.113 [0.046, 0.196] | 0.00 | 0.58 |
| Attribution patching (noising) | 0.317 | 0.417 | 0.412 [0.292, 0.537] | 0.196 [0.100, 0.300] | 0.00 | 0.53 |
| Attribution patching (denoising) | 0.067 | 0.100 | 0.100 [0.033, 0.183] | 0.300 [0.200, 0.417] | 0.00 | 0.72 |
| Integrated gradients (counterfactual baseline) | 0.383 | 0.517 | 0.512 [0.383, 0.633] | 0.346 [0.229, 0.471] | 0.00 | 0.47 |
| Gradient x input | 0.033 | 0.050 | 0.046 [0.000, 0.100] | 0.000 [0.000, 0.000] | 0.00 | 0.45 |
| Leave-one-out token swap (input) | 0.867 | 1.000 | 0.983 [0.963, 1.000] | 0.096 [0.033, 0.175] | 0.00 | 0.00 |
| Random, same size (null) | 0.008 (expected by chance) | 0.002 | 0.010 [0.008, 0.013] | 0.013 [0.008, 0.020] | n/a | n/a |
| Ground-truth set (reference) | 1.000 | 0.967 | 0.971 [0.942, 0.992] | 0.000 [0.000, 0.000] | 0.00 | 0.03 |

held-out counterfactuals: 240/240 admissible, over 60 cases. Held-out and steering columns are mean per-case rates with bootstrap 95% CIs.
sanity: inputs_embeds vs input_ids max prob diff (max over cases) 0.0000; IG completeness error (median) 5.523

### POOLED (all cells)

valid 240; cut found 237 (0.988 [0.964, 0.996]); mean size 2.26; cut equals ground truth 197/237 (0.831 [0.778, 0.874]); reproduces the submission's cut on 154/165 cases with a reference

| Selection rule (size matched to the cut) | recovers ground truth | passes dual, selection CF (in-sample) | passes dual, HELD-OUT CFs | steers to the held-out CF's answer | sufficient only | necessary only |
|---|---|---|---|---|---|---|
| Dual cut (ours) | 0.831 | 1.000 | 0.903 [0.871, 0.932] | 0.071 [0.040, 0.104] | 0.00 | 0.00 |
| Activation patching, min(restore, ablate) per position | 0.422 | 0.527 | 0.470 [0.409, 0.535] | 0.050 [0.024, 0.079] | 0.00 | 0.46 |
| Activation patching, restore per position | 0.278 | 0.380 | 0.331 [0.276, 0.389] | 0.109 [0.071, 0.151] | 0.00 | 0.61 |
| Activation patching, ablate per position | 0.835 | 0.954 | 0.899 [0.866, 0.928] | 0.069 [0.038, 0.101] | 0.01 | 0.04 |
| Greedy sufficiency-only search | 0.738 | 0.903 | 0.809 [0.762, 0.854] | 0.077 [0.045, 0.111] | 0.00 | 0.09 |
| Greedy necessity-only search | 0.257 | 0.338 | 0.302 [0.247, 0.359] | 0.054 [0.028, 0.084] | 0.00 | 0.66 |
| Attribution patching (noising) | 0.228 | 0.329 | 0.302 [0.245, 0.357] | 0.194 [0.145, 0.246] | 0.01 | 0.60 |
| Attribution patching (denoising) | 0.118 | 0.186 | 0.170 [0.124, 0.216] | 0.220 [0.170, 0.276] | 0.00 | 0.62 |
| Integrated gradients (counterfactual baseline) | 0.405 | 0.540 | 0.481 [0.419, 0.544] | 0.382 [0.320, 0.438] | 0.00 | 0.44 |
| Gradient x input | 0.034 | 0.055 | 0.052 [0.025, 0.081] | 0.024 [0.007, 0.045] | 0.00 | 0.53 |
| Leave-one-out token swap (input) | 0.840 | 0.958 | 0.896 [0.860, 0.927] | 0.082 [0.049, 0.120] | 0.01 | 0.03 |
| Random, same size (null) | 0.007 (expected by chance) | 0.009 | 0.020 [0.011, 0.030] | 0.020 [0.010, 0.032] | n/a | n/a |
| Ground-truth set (reference) | 1.000 | 0.928 | 0.916 [0.884, 0.944] | 0.000 [0.000, 0.000] | 0.01 | 0.06 |

held-out counterfactuals: 948/948 admissible, over 237 cases. Held-out and steering columns are mean per-case rates with bootstrap 95% CIs.
sanity: inputs_embeds vs input_ids max prob diff (max over cases) 0.0000; IG completeness error (median) 6.452

## Experiment 2: which positions form the cut at each depth

### gemma2_it_9b_pack_a (20 cases, 42 layers)

| depth | P1 cut found | P1 size | P1 = ground truth | P1 roles (share of cut positions) | P2 cut found | P2 size | P2 roles | mid-layer cut still passes here |
|---|---|---|---|---|---|---|---|---|
| 0.119 | 1.00 | 1.85 | 0.75 | selected_value_changed 0.54, selector_changed 0.43, other_value_changed 0.03 | 1.00 | 1.85 | selected_value_changed 0.54, selector_changed 0.43, other_value_changed 0.03 | 1.00 |
| 0.238 | 1.00 | 1.85 | 0.75 | selected_value_changed 0.54, selector_changed 0.43, other_value_changed 0.03 | 1.00 | 1.85 | selected_value_changed 0.54, selector_changed 0.43, other_value_changed 0.03 | 0.94 |
| 0.381 | 1.00 | 2.00 | 0.60 | selected_value_changed 0.50, selector_changed 0.40, selector_line_other 0.07 | 1.00 | 2.00 | selected_value_changed 0.50, selector_changed 0.40, selector_line_other 0.07 | 0.89 |
| 0.5 | 0.90 | 2.28 | 0.56 | selected_value_changed 0.44, selector_changed 0.39, other_value_changed 0.10 | 0.85 | 2.18 | selected_value_changed 0.46, selector_changed 0.41, other_value_changed 0.08 | 1.00 |
| 0.619 | 0.20 | 1.75 | 0.00 | selected_value_changed 0.57, other_line_other 0.14, selector_changed 0.14 | 0.70 | 2.07 | selected_value_changed 0.48, final_position 0.41, selector_changed 0.07 | 0.11 |
| 0.762 | 0.00 | 0.00 | n/a | - | 0.95 | 2.00 | final_position 0.50, selected_value_changed 0.42, answer_prompt 0.05 | 0.00 |
| 0.881 | 0.00 | 0.00 | n/a | - | 1.00 | 1.25 | final_position 0.80, answer_prompt 0.12, selected_value_changed 0.08 | 0.00 |

Overlap of the P1 cut between consecutive depths (cases where both depths have a cut):

| depth pair | n | mean Jaccard | chance Jaccard (same sizes, same pool) | exact same set |
|---|---|---|---|---|
| 0.119 to 0.238 | 20 | 1.000 | 0.068 | 1.000 |
| 0.238 to 0.381 | 20 | 0.950 | 0.071 | 0.850 |
| 0.381 to 0.5 | 18 | 0.829 | 0.074 | 0.556 |
| 0.5 to 0.619 | 4 | 0.750 | 0.066 | 0.500 |

### qwen_instruct_7b_pack_a (20 cases, 28 layers)

| depth | P1 cut found | P1 size | P1 = ground truth | P1 roles (share of cut positions) | P2 cut found | P2 size | P2 roles | mid-layer cut still passes here |
|---|---|---|---|---|---|---|---|---|
| 0.143 | 1.00 | 3.20 | 0.85 | selected_value_changed 0.31, selector_changed 0.30, other_line_other 0.12 | 0.90 | 2.00 | selected_value_changed 0.50, selector_changed 0.47, other_value_changed 0.03 | 0.95 |
| 0.25 | 1.00 | 2.70 | 0.90 | selected_value_changed 0.37, selector_changed 0.37, other_line_other 0.09 | 0.95 | 2.05 | selected_value_changed 0.49, selector_changed 0.49, other_value_changed 0.03 | 0.95 |
| 0.357 | 1.00 | 2.65 | 0.90 | selected_value_changed 0.38, selector_changed 0.36, other_line_other 0.09 | 0.90 | 2.00 | selected_value_changed 0.50, selector_changed 0.47, other_value_changed 0.03 | 0.95 |
| 0.5 | 1.00 | 2.55 | 0.85 | selected_value_changed 0.39, selector_changed 0.37, other_line_other 0.08 | 0.95 | 2.05 | selected_value_changed 0.49, selector_changed 0.46, other_value_changed 0.05 | 1.00 |
| 0.643 | 0.90 | 2.78 | 0.50 | selected_value_changed 0.36, selector_changed 0.36, selector_line_other 0.14 | 0.90 | 2.56 | selected_value_changed 0.39, selector_changed 0.39, final_position 0.09 | 0.45 |
| 0.75 | 0.05 | 3.00 | 0.00 | selected_value_changed 0.33, other_line_other 0.33, other_value_changed 0.33 | 0.95 | 2.26 | selected_value_changed 0.44, final_position 0.42, answer_prompt 0.09 | 0.00 |
| 0.857 | 0.00 | 0.00 | n/a | - | 1.00 | 1.55 | final_position 0.65, selected_value_changed 0.29, answer_prompt 0.03 | 0.00 |

Overlap of the P1 cut between consecutive depths (cases where both depths have a cut):

| depth pair | n | mean Jaccard | chance Jaccard (same sizes, same pool) | exact same set |
|---|---|---|---|---|
| 0.143 to 0.25 | 20 | 0.937 | 0.124 | 0.850 |
| 0.25 to 0.357 | 20 | 0.983 | 0.125 | 0.950 |
| 0.357 to 0.5 | 20 | 0.973 | 0.116 | 0.900 |
| 0.5 to 0.643 | 18 | 0.730 | 0.104 | 0.444 |
| 0.643 to 0.75 | 1 | 0.500 | 0.116 | 0.000 |

### qwen_instruct_7b_pack_b (20 cases, 28 layers)

| depth | P1 cut found | P1 size | P1 = ground truth | P1 roles (share of cut positions) | P2 cut found | P2 size | P2 roles | mid-layer cut still passes here |
|---|---|---|---|---|---|---|---|---|
| 0.143 | 1.00 | 2.10 | 0.90 | selected_value_changed 0.48, selector_changed 0.48, other_value_changed 0.05 | 1.00 | 2.10 | selected_value_changed 0.48, selector_changed 0.48, other_value_changed 0.05 | 0.95 |
| 0.25 | 1.00 | 2.05 | 0.95 | selected_value_changed 0.49, selector_changed 0.49, other_value_changed 0.02 | 1.00 | 2.05 | selected_value_changed 0.49, selector_changed 0.49, other_value_changed 0.02 | 1.00 |
| 0.357 | 1.00 | 2.30 | 0.90 | selected_value_changed 0.43, selector_changed 0.43, selected_line_other 0.07 | 0.90 | 2.06 | selected_value_changed 0.49, selector_changed 0.49, other_value_changed 0.03 | 1.00 |
| 0.5 | 1.00 | 2.15 | 0.85 | selected_value_changed 0.47, selector_changed 0.47, other_value_changed 0.05 | 0.90 | 2.11 | selected_value_changed 0.47, selector_changed 0.47, other_value_changed 0.05 | 1.00 |
| 0.643 | 0.80 | 2.44 | 0.56 | selected_value_changed 0.41, selector_changed 0.41, other_value_changed 0.15 | 0.80 | 2.50 | selected_value_changed 0.40, selector_changed 0.40, other_value_changed 0.10 | 0.55 |
| 0.75 | 0.00 | 0.00 | n/a | - | 1.00 | 2.05 | final_position 0.49, selected_value_changed 0.46, answer_prompt 0.05 | 0.00 |
| 0.857 | 0.00 | 0.00 | n/a | - | 1.00 | 1.75 | final_position 0.57, selected_value_changed 0.34, answer_prompt 0.06 | 0.00 |

Overlap of the P1 cut between consecutive depths (cases where both depths have a cut):

| depth pair | n | mean Jaccard | chance Jaccard (same sizes, same pool) | exact same set |
|---|---|---|---|---|
| 0.143 to 0.25 | 20 | 0.983 | 0.088 | 0.950 |
| 0.25 to 0.357 | 20 | 0.964 | 0.089 | 0.950 |
| 0.357 to 0.5 | 20 | 0.931 | 0.090 | 0.850 |
| 0.5 to 0.643 | 16 | 0.885 | 0.095 | 0.688 |

## Experiment 3: examples

Controlled benchmark, submission's own case files: is the located cut exactly the task's ground-truth set (changed selector token + changed value token of the selected branch)?

| cell | cut found | cut == ground truth | cut contains ground truth |
|---|---|---|---|
| phase2:qwen_instruct_7b:pack_a | 100/100 | 87 (0.870 [0.790, 0.922]) | 97 (0.970 [0.915, 0.990]) |
| phase2:qwen_instruct_7b:pack_b | 100/100 | 86 (0.860 [0.779, 0.915]) | 100 (1.000 [0.963, 1.000]) |
| phase3:qwen_instruct_14b:pack_a | 60/60 | 60 (1.000 [0.940, 1.000]) | 60 (1.000 [0.940, 1.000]) |
| phase3:qwen_instruct_14b:pack_b | 60/60 | 57 (0.950 [0.863, 0.983]) | 60 (1.000 [0.940, 1.000]) |
| phase3:gemma2_it_9b:pack_a | 56/60 | 38 (0.679 [0.548, 0.786]) | 55 (0.982 [0.906, 0.997]) |

Rendered examples: `exp3a_examples.md` (markdown) and `exp3a_examples.tex` (LaTeX, for the appendix).

**exp3b_squad_gemma2_it_9b**: valid 40; cut found 21 (mean size 1.14; cut is the span's first token alone in 18); not found 19, of which 5 become identifiable once the tokens right after the span are allowed (5 of those use a post-span position). Rendered: `exp3b_squad_gemma2_it_9b.md`.

**exp3b_squad_qwen_instruct_7b**: valid 40; cut found 38 (mean size 1.39; cut is the span's first token alone in 24); not found 2, of which 1 become identifiable once the tokens right after the span are allowed (1 of those use a post-span position). Rendered: `exp3b_squad_qwen_instruct_7b.md`.
