# A Narrow Residual Bottleneck from Evidence to Answer in Language Models

**Vinh Pham, Jevon Twitty, Shihao Yang, Jiecheng Lu** (Georgia Institute of Technology)

**Paper:** [preprint (PDF)](https://vpham47.github.io/files/Narrow_Residual_Bottleneck_Preprint%20(3).pdf)

![Figure 1 of the paper](assets/figure1.png)

*Figure 1 of the paper.* **(a)** The two tests. **(b)** The located cut against random
sets of the same size. **(c)** Cut size as a distribution. **(d)** The top heads by an
importance ranking almost never pass the test the cut passes. **(e)** The cut across layer
depth. **(f)** Editing only the cut against an importance-ranked set and a random set.

This repository holds the code and the per-case result files behind every table in the
paper.

## The idea

When a language model answers a question about a passage, where inside the model must the
deciding information pass? Instead of ranking components by importance, we look for the
bottleneck: the smallest set of internal positions the evidence must pass through to reach
the answer, which we call **the cut**. Importance and bottleneck are not the same object:
many components can each be important without any small set of them forming a neck that all
the information funnels through.

To build a controlled test, we take a prompt the model answers correctly and make a scrubbed
copy (an edited version in which the evidence is changed so the correct answer flips; we also
call it the counterfactual, and the original the clean prompt). Given a candidate set of
positions:

1. **Restore (sufficiency).** Copy the original hidden state at those positions into the
   scrubbed run and ask whether the correct answer returns.
2. **Ablate (necessity).** Copy the scrubbed state into the original run and ask whether the
   answer breaks.

A size-matched permutation null makes this falsifiable: the cut must pass far more often
than random sets of its size.

## Main findings

1. **A falsifiable test for a narrow bottleneck.** We define the cut as the smallest set of
   evidence-token positions, at a single residual-stream layer, that both restores a scrubbed
   prompt and severs a clean one, and we require it to pass both far more often than random
   sets of the same size. The cut passes in 0.98 of cases against 0.01 for random sets, using
   two to three positions (Section 4.1).
2. **The cut is the right set, not an artifact of the test that found it.** Without being
   told which tokens matter, the search recovers the task's two deciding tokens in 0.87 of
   cases. The cut, kept fixed after it is found on one counterfactual, passes on new
   counterfactuals in 0.90 of cases against 0.02 for random sets. Replacing it with a neutral
   state that favors no answer still breaks the answer in 0.85 of cases, so the answer
   depends on what the cut holds, not on a competing state injected there (Section 4.2).
3. **A bottleneck is not the top of an importance ranking.** We also run the same search over
   attention heads. Holding the set size, the two-sided test, and the model fixed and
   changing only how the set is selected, the same-size set of heads ranked highest by direct
   logit attribution fails the test the cut passes, across four model families, with a
   random-head control passing in exactly none. At the position level, same-size sets chosen
   by causal patching, attribution patching, or integrated gradients pass on new
   counterfactuals in at most 0.57 of cases, against 0.90 for the cut (Section 4.3).
4. **The cut is a useful edit target and holds on real text.** At equal edit budget, patching
   only the cut breaks the answer in every case, against 0.20 to 0.53 for a random set of the
   same size (Section 4.4). The narrow cut reappears on real single-hop, multi-hop,
   arithmetic, and long-context question answering, where random sets drawn from the context
   the counterfactual changes never pass, and across three normalization schemes
   (Section 4.5).

## Repository layout

```
experiment/                 main experiment code and result files
  custom_experiment.py      model specs, prompts, patching, restore/ablate scores
  phase2_finer_cut.py       cut search, dual test, and size-matched null
  e4_head_level_cut.py      the same test over attention heads
  ext3_downstream_utility.py      editing at equal budget
  ext4_*.py, ext5_*.py      real-data replication (SQuAD, HotpotQA, GSM8K, NQ)
  norm_audit.py             checks the patch site across normalization schemes
  panel*.py, layerband_cut.py     dose response, per-case significance,
                            corruption transfer, layer-depth profile
  run_*.sh                  batch drivers for each experiment block
  custom_outputs/           per-cell result files (*_summary.json, *_cases.csv)
  analysis/                 per-experiment write-ups
exp4/experiment/            head-level dissociation across four model families
additional_experiments/     held-out tests, baselines, examples, layer overlap,
                            mean ablation, and changed-position nulls on real text
assets/figure1.png          Figure 1
```

`additional_experiments/` has its own README.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Models are public Hugging Face checkpoints and download on first use: instruct-tuned
Qwen2.5, Qwen3, Gemma2, Gemma3, Llama-3.2, Mistral, and OLMo2, plus Qwen2.5-7B-Base and
Pythia (see `MODEL_SPECS` in `experiment/custom_experiment.py`). The controlled-benchmark
cells fit on a single 24 to 48 GB GPU for models up to 14B.

## Quick start

Run the core test (cut search, dual test, and size-matched null) on one model:

```bash
cd experiment
python3 phase2_finer_cut.py --workspace . --model-key qwen_instruct_7b \
    --packs pack_a --max-examples 60 --n-null 12 --max-valid-per-cell 60 --tag demo
```

## Where each table comes from

Result files are in `experiment/custom_outputs/` unless another path is given. A few tables
are regenerated by running the listed script.

| Paper table | Files or script |
|---|---|
| 1. Core result | `phase2_qwen_instruct_7b_summary.json` (+ `_pack_{a,b}_cases.csv`), `phase3_qwen_instruct_14b_summary.json`, `phase3_gemma2_it_9b_summary.json`, `phase4_qwen3_8b_pack_{a,b}_cases.csv` |
| 2. Ground-truth recovery | `additional_experiments/outputs/exp3a_anatomy.json` (from `r1_exp3a_examples_controlled.py`) |
| 3. Importance ranking vs. cut (heads) | `exp4/experiment/custom_outputs/ext2repro_qwen_instruct_7b_pack_{a,b}_summary.json`, `ext2e4_{gemma2_it_9b,qwen3_8b,llama32_it_3b}_pack_{a,b}_summary.json` |
| 4. Baselines on held-out counterfactuals | `additional_experiments/outputs/`: `exp1_*.jsonl`, `exp1b_*.jsonl`, summarized in `R1_RESULTS.md` and `R1_ROUND2.md` |
| 5. Editing at equal budget | `ext3_*_summary.json` |
| 6. Real-data replication | cut-found and size: `ext4{b,c}_*_summary.json`, `ext5_{gsm8k,hotpot}_*_summary.json`, `ext5nq_*_summary.json`; null columns: `additional_experiments/outputs/r2exp2_*.jsonl`, summarized in `R2_RESULTS.md` |
| 7. Patch-site audit | `norm_audit.json`, `norm_audit_gemma3.json` |
| 8. Real-task construction | builders in `ext4_external_squad.py`, `ext4b_freeform_qa.py`, `ext4c_freeform_qa_pool.py`, `ext5_task_diversity.py`; sources in `external_data_sources.md` |
| 9. Threshold sensitivity | `stats_rigor.py` on the `*_cases.csv` files |
| 10. Null-pool sensitivity | `e9_null_pool_sensitivity.json` |
| 11. Base vs. instruct | `run_e6.sh` |
| 12. Per-case significance | `panelB_{qwen_instruct_7b,gemma2_it_9b}_pvalues.csv` |
| 13. Scale (exploratory) | `qwen_ladder_consolidated.json`, `e2_crossing_growth_report*.json`, `summarize_qwen_ladder.py` |
| 14. Selection rules | defined in `additional_experiments/r1_exp1_baselines_heldout.py` |
| 15. SQuAD examples | `additional_experiments/outputs/exp3b_squad_*.md` |
| 16. Mean ablation | `additional_experiments/outputs/r2exp1_*.jsonl`, summarized in `R2_RESULTS.md` |
| 17. Heads per model and pack | same files as Table 3 |
| 18. Dose response | `panelA_qwen_instruct_7b_pack_{a,b}_doseresponse.csv` |
| 19. Editing, full table | `ext3_*_summary.json`, `ext3_*_pack_{a,b}.csv` |
| 20. Real-data diagnostics | `run_e1.sh` |
| 21, 22. Corruption robustness | `e5_*_summary.json`, `e5_*_overlap.csv` |
| 23, 24. Corruption transfer | `run_panelC_xfer.sh` |
| 25. Layer-band depth profile | `layerband_{qwen_instruct_7b,gemma2_it_9b}_pack_*_cases.csv` |
| 26. Positions across depth | `additional_experiments/outputs/exp2_*.jsonl`, summarized in `R1_RESULTS.md` |
| 27. Coverage | derived from the Table 6 files |
| 28. Pythia | `pythia_negctrl_*.json` |

## Citation

```bibtex
@article{pham2026narrow,
  title   = {A Narrow Residual Bottleneck from Evidence to Answer in Language Models},
  author  = {Pham, Vinh and Twitty, Jevon and Yang, Shihao and Lu, Jiecheng},
  note    = {Preprint},
  url     = {https://vpham47.github.io/files/Narrow_Residual_Bottleneck_Preprint%20(3).pdf},
  year    = {2026}
}
```

## License

MIT License (see `LICENSE`). Model checkpoints and the datasets (SQuAD, HotpotQA, GSM8K,
Natural Questions) are governed by their own licenses.
