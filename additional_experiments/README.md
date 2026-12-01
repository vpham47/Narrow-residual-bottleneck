# Additional experiments

These experiments check the cut on things the search never sees, compare it with other ways
of choosing a set, test whether it is still needed when nothing competes with the answer, and
redraw the real-data nulls from positions the counterfactual changes. They reuse the paper's
own code (`../experiment/custom_experiment.py`, `../experiment/phase2_finer_cut.py`,
`../experiment/ext4b_freeform_qa.py`, `../exp4/experiment/ext2_writer_unit_cut.py`) with the
same prompts, layer (L = floor(layers/2)), candidate pool, and thresholds (theta = 0.8,
tau_harm = 0.20). Results are in `outputs/`.

| Script | Paper | What it measures |
|---|---|---|
| `r1_exp3a_examples_controlled.py` | Table 2, example in Section 4.2 | How often the cut equals the task's deciding tokens (selector token plus the selected value), on the case files behind Table 1. CPU only. |
| `r1_exp1_baselines_heldout.py` | Tables 4 and 14, Appendix G | The cut against same-size selection rules and a random set, scored on ground-truth recovery and on the dual test with four new counterfactuals per item. |
| `r1_exp1b_ig_rerun.py` | Table 4 | Integrated gradients re-scored with 256 steps. |
| `r1_exp2_layer_migration.py` | Table 26, Section 4.6 | Which positions form the cut at each depth, their overlap against chance, and whether the mid-layer cut still passes at other depths. |
| `r1_exp3b_examples_squad.py` | Table 15 | SQuAD examples with the located tokens. |
| `r2_exp1_mean_ablation.py` | Table 16, Appendix H, Section 4.2 | Replaces the cut with a neutral mean state that favors no answer, with controls. |
| `r2_exp2_changed_controls.py` | Table 6 (null columns) | Real-data nulls drawn only from positions whose layer-L state the counterfactual changes. |
| `r1_summarize.py`, `r1_summarize_round2.py`, `r2_summarize.py` | | Write `outputs/R1_RESULTS.md`, `outputs/R1_ROUND2.md`, and `outputs/R2_RESULTS.md` from the case files. CPU only. |
| `r1_common.py`, `r2_common.py` | | Shared helpers. |

## Run (one GPU, from this folder)

```bash
bash run_heldout_and_baselines.sh    # Tables 2, 4, 15, 26 -> outputs/R1_RESULTS.md
bash run_ig_256_steps.sh             # integrated gradients at 256 steps -> outputs/R1_ROUND2.md
bash run_mean_ablation_and_nulls.sh  # Tables 6 (nulls) and 16 -> outputs/R2_RESULTS.md
```

Run them in this order: the mean-ablation stage reads the cuts written by the first script.
`EXP_DIR` and `EXP4_DIR` default to `../experiment` and `../exp4/experiment`.
