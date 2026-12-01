# Integrated gradients re-scored with 256 steps

## A. Paper's layer, integrated gradients re-scored with 256 steps

_gemma2_it_9b_pack_a: layer 21 of 42_

### gemma2_it_9b_pack_a (exp1)

valid 60; cut found 57 (0.950 [0.863, 0.983]); mean size 2.09; cut equals ground truth 37/57 (0.649 [0.519, 0.760]); reproduces the submission's cut on 31/35 cases with a reference

| Selection rule (size matched to the cut) | recovers ground truth | passes dual, selection CF (in-sample) | passes dual, HELD-OUT CFs | sufficient only | necessary only |
|---|---|---|---|---|---|
| Dual cut (ours) | 0.649 | 1.000 | 0.702 [0.605, 0.794] | 0.00 | 0.00 |
| Activation patching, min(restore, ablate) per position | 0.193 | 0.456 | 0.285 [0.184, 0.390] | 0.00 | 0.54 |
| Activation patching, restore per position | 0.105 | 0.368 | 0.224 [0.136, 0.316] | 0.00 | 0.63 |
| Activation patching, ablate per position | 0.632 | 0.860 | 0.675 [0.570, 0.776] | 0.00 | 0.14 |
| Greedy sufficiency-only search | 0.649 | 1.000 | 0.702 [0.605, 0.794] | 0.00 | 0.00 |
| Greedy necessity-only search | 0.123 | 0.351 | 0.224 [0.140, 0.316] | 0.00 | 0.65 |
| Attribution patching (noising) | 0.088 | 0.316 | 0.211 [0.123, 0.307] | 0.00 | 0.60 |
| Attribution patching (denoising) | 0.281 | 0.474 | 0.390 [0.276, 0.504] | 0.00 | 0.49 |
| Integrated gradients (counterfactual baseline) | 0.509 | 0.754 | 0.592 [0.478, 0.706] | 0.00 | 0.21 |
| Gradient x input | 0.070 | 0.105 | 0.088 [0.018, 0.158] | 0.00 | 0.49 |
| Leave-one-out token swap (input) | 0.649 | 0.877 | 0.667 [0.561, 0.768] | 0.00 | 0.12 |
| Random, same size (null) | 0.004 (expected by chance) | 0.001 | 0.014 [0.007, 0.023] | n/a | n/a |
| Ground-truth set (reference) | 1.000 | 0.807 | 0.750 [0.645, 0.851] | 0.00 | 0.19 |

held-out counterfactuals: 228/228 admissible, over 57 cases. Held-out columns are mean per-case rates with bootstrap 95% CIs.
sanity: inputs_embeds vs input_ids max prob diff (max over cases) 0.0000; IG completeness error (median) 0.118

IG (256 steps) convergence for gemma2_it_9b_pack_a: median relative completeness error 0.009; cases within 10% of exact: 1.00 (n=57)

_qwen_instruct_14b_pack_a: layer 24 of 48_

### qwen_instruct_14b_pack_a (exp1)

valid 60; cut found 60 (1.000 [0.940, 1.000]); mean size 2.02; cut equals ground truth 59/60 (0.983 [0.911, 0.997]); reproduces the submission's cut on 37/37 cases with a reference

| Selection rule (size matched to the cut) | recovers ground truth | passes dual, selection CF (in-sample) | passes dual, HELD-OUT CFs | sufficient only | necessary only |
|---|---|---|---|---|---|
| Dual cut (ours) | 0.983 | 1.000 | 1.000 [1.000, 1.000] | 0.00 | 0.00 |
| Activation patching, min(restore, ablate) per position | 0.617 | 0.617 | 0.617 [0.500, 0.750] | 0.00 | 0.38 |
| Activation patching, restore per position | 0.400 | 0.400 | 0.400 [0.283, 0.517] | 0.00 | 0.58 |
| Activation patching, ablate per position | 0.983 | 1.000 | 1.000 [1.000, 1.000] | 0.00 | 0.00 |
| Greedy sufficiency-only search | 0.817 | 0.833 | 0.833 [0.733, 0.917] | 0.00 | 0.15 |
| Greedy necessity-only search | 0.150 | 0.150 | 0.150 [0.067, 0.250] | 0.00 | 0.85 |
| Attribution patching (noising) | 0.283 | 0.283 | 0.283 [0.167, 0.400] | 0.00 | 0.67 |
| Attribution patching (denoising) | 0.067 | 0.067 | 0.067 [0.017, 0.133] | 0.00 | 0.73 |
| Integrated gradients (counterfactual baseline) | 0.483 | 0.500 | 0.500 [0.383, 0.633] | 0.00 | 0.50 |
| Gradient x input | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 0.00 | 0.77 |
| Leave-one-out token swap (input) | 0.983 | 1.000 | 1.000 [1.000, 1.000] | 0.00 | 0.00 |
| Random, same size (null) | 0.009 (expected by chance) | 0.001 | 0.008 [0.005, 0.011] | n/a | n/a |
| Ground-truth set (reference) | 1.000 | 1.000 | 1.000 [1.000, 1.000] | 0.00 | 0.00 |

held-out counterfactuals: 240/240 admissible, over 60 cases. Held-out columns are mean per-case rates with bootstrap 95% CIs.
sanity: inputs_embeds vs input_ids max prob diff (max over cases) 0.0000; IG completeness error (median) 1.865

IG (256 steps) convergence for qwen_instruct_14b_pack_a: median relative completeness error 0.039; cases within 10% of exact: 0.85 (n=60)

_qwen_instruct_7b_pack_a: layer 14 of 28_

### qwen_instruct_7b_pack_a (exp1)

valid 60; cut found 60 (1.000 [0.940, 1.000]); mean size 2.80; cut equals ground truth 49/60 (0.817 [0.701, 0.894]); reproduces the submission's cut on 44/49 cases with a reference

| Selection rule (size matched to the cut) | recovers ground truth | passes dual, selection CF (in-sample) | passes dual, HELD-OUT CFs | sufficient only | necessary only |
|---|---|---|---|---|---|
| Dual cut (ours) | 0.817 | 1.000 | 0.917 [0.854, 0.971] | 0.00 | 0.00 |
| Activation patching, min(restore, ablate) per position | 0.433 | 0.517 | 0.463 [0.342, 0.588] | 0.00 | 0.47 |
| Activation patching, restore per position | 0.283 | 0.350 | 0.296 [0.188, 0.408] | 0.00 | 0.63 |
| Activation patching, ablate per position | 0.850 | 0.950 | 0.925 [0.867, 0.971] | 0.03 | 0.02 |
| Greedy sufficiency-only search | 0.650 | 0.833 | 0.762 [0.662, 0.858] | 0.00 | 0.17 |
| Greedy necessity-only search | 0.383 | 0.433 | 0.412 [0.296, 0.537] | 0.00 | 0.57 |
| Attribution patching (noising) | 0.217 | 0.300 | 0.296 [0.188, 0.408] | 0.03 | 0.62 |
| Attribution patching (denoising) | 0.067 | 0.117 | 0.133 [0.058, 0.225] | 0.00 | 0.53 |
| Integrated gradients (counterfactual baseline) | 0.467 | 0.617 | 0.562 [0.442, 0.675] | 0.00 | 0.37 |
| Gradient x input | 0.033 | 0.067 | 0.075 [0.017, 0.142] | 0.00 | 0.40 |
| Leave-one-out token swap (input) | 0.850 | 0.950 | 0.921 [0.858, 0.971] | 0.03 | 0.02 |
| Random, same size (null) | 0.008 (expected by chance) | 0.030 | 0.046 [0.016, 0.089] | n/a | n/a |
| Ground-truth set (reference) | 1.000 | 0.933 | 0.933 [0.879, 0.979] | 0.03 | 0.03 |

held-out counterfactuals: 240/240 admissible, over 60 cases. Held-out columns are mean per-case rates with bootstrap 95% CIs.
sanity: inputs_embeds vs input_ids max prob diff (max over cases) 0.0000; IG completeness error (median) 0.619

IG (256 steps) convergence for qwen_instruct_7b_pack_a: median relative completeness error 0.023; cases within 10% of exact: 1.00 (n=60)

_qwen_instruct_7b_pack_b: layer 14 of 28_

### qwen_instruct_7b_pack_b (exp1)

valid 60; cut found 60 (1.000 [0.940, 1.000]); mean size 2.13; cut equals ground truth 52/60 (0.867 [0.758, 0.931]); reproduces the submission's cut on 42/44 cases with a reference

| Selection rule (size matched to the cut) | recovers ground truth | passes dual, selection CF (in-sample) | passes dual, HELD-OUT CFs | sufficient only | necessary only |
|---|---|---|---|---|---|
| Dual cut (ours) | 0.867 | 1.000 | 0.983 [0.963, 1.000] | 0.00 | 0.00 |
| Activation patching, min(restore, ablate) per position | 0.433 | 0.517 | 0.508 [0.383, 0.633] | 0.00 | 0.47 |
| Activation patching, restore per position | 0.317 | 0.400 | 0.400 [0.283, 0.533] | 0.00 | 0.58 |
| Activation patching, ablate per position | 0.867 | 1.000 | 0.983 [0.963, 1.000] | 0.00 | 0.00 |
| Greedy sufficiency-only search | 0.833 | 0.950 | 0.933 [0.867, 0.983] | 0.00 | 0.03 |
| Greedy necessity-only search | 0.367 | 0.417 | 0.417 [0.300, 0.550] | 0.00 | 0.58 |
| Attribution patching (noising) | 0.317 | 0.417 | 0.412 [0.292, 0.537] | 0.00 | 0.53 |
| Attribution patching (denoising) | 0.067 | 0.100 | 0.100 [0.033, 0.183] | 0.00 | 0.72 |
| Integrated gradients (counterfactual baseline) | 0.517 | 0.633 | 0.642 [0.517, 0.758] | 0.00 | 0.33 |
| Gradient x input | 0.033 | 0.050 | 0.046 [0.000, 0.100] | 0.00 | 0.45 |
| Leave-one-out token swap (input) | 0.867 | 1.000 | 0.983 [0.963, 1.000] | 0.00 | 0.00 |
| Random, same size (null) | 0.008 (expected by chance) | 0.002 | 0.010 [0.008, 0.013] | n/a | n/a |
| Ground-truth set (reference) | 1.000 | 0.967 | 0.971 [0.942, 0.992] | 0.00 | 0.03 |

held-out counterfactuals: 240/240 admissible, over 60 cases. Held-out columns are mean per-case rates with bootstrap 95% CIs.
sanity: inputs_embeds vs input_ids max prob diff (max over cases) 0.0000; IG completeness error (median) 0.631

IG (256 steps) convergence for qwen_instruct_7b_pack_b: median relative completeness error 0.023; cases within 10% of exact: 1.00 (n=60)

### POOLED (exp1)

valid 240; cut found 237 (0.988 [0.964, 0.996]); mean size 2.26; cut equals ground truth 197/237 (0.831 [0.778, 0.874]); reproduces the submission's cut on 154/165 cases with a reference

| Selection rule (size matched to the cut) | recovers ground truth | passes dual, selection CF (in-sample) | passes dual, HELD-OUT CFs | sufficient only | necessary only |
|---|---|---|---|---|---|
| Dual cut (ours) | 0.831 | 1.000 | 0.903 [0.871, 0.932] | 0.00 | 0.00 |
| Activation patching, min(restore, ablate) per position | 0.422 | 0.527 | 0.470 [0.409, 0.535] | 0.00 | 0.46 |
| Activation patching, restore per position | 0.278 | 0.380 | 0.331 [0.276, 0.389] | 0.00 | 0.61 |
| Activation patching, ablate per position | 0.835 | 0.954 | 0.899 [0.866, 0.928] | 0.01 | 0.04 |
| Greedy sufficiency-only search | 0.738 | 0.903 | 0.809 [0.762, 0.854] | 0.00 | 0.09 |
| Greedy necessity-only search | 0.257 | 0.338 | 0.302 [0.247, 0.359] | 0.00 | 0.66 |
| Attribution patching (noising) | 0.228 | 0.329 | 0.302 [0.245, 0.357] | 0.01 | 0.60 |
| Attribution patching (denoising) | 0.118 | 0.186 | 0.170 [0.124, 0.216] | 0.00 | 0.62 |
| Integrated gradients (counterfactual baseline) | 0.494 | 0.624 | 0.574 [0.515, 0.635] | 0.00 | 0.35 |
| Gradient x input | 0.034 | 0.055 | 0.052 [0.025, 0.081] | 0.00 | 0.53 |
| Leave-one-out token swap (input) | 0.840 | 0.958 | 0.896 [0.860, 0.927] | 0.01 | 0.03 |
| Random, same size (null) | 0.007 (expected by chance) | 0.009 | 0.020 [0.011, 0.030] | n/a | n/a |
| Ground-truth set (reference) | 1.000 | 0.928 | 0.916 [0.884, 0.944] | 0.01 | 0.06 |

held-out counterfactuals: 948/948 admissible, over 237 cases. Held-out columns are mean per-case rates with bootstrap 95% CIs.
sanity: inputs_embeds vs input_ids max prob diff (max over cases) 0.0000; IG completeness error (median) 0.594
