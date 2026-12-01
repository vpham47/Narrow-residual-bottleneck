# This project — Ext-5-NQ: Long-Context / Large-Candidate-Pool Stress Test

> Date: 2026-06-19. Closes the one open external-data item (`report.md` §5d / §9): does the
> narrow null-beating neck survive when the candidate pool is **hundreds of positions** rather
> than the ~10–19 of HotpotQA/GSM8K? Dataset: **Natural Questions (long)** — real Wikipedia
> documents (3k–12k NQ tokens) with gold short-answer spans. Same dual restore-and-sever +
> permutation-null protocol (`ext5_task_diversity.py build_nq`, shared `ext4_external_squad`
> scoring engine). QuALITY (the originally-named seed) was unusable — no evidence-span
> annotation in its public release — so NQ-long is the correct evidence-span-bearing vehicle.

## Why this is the hard test

The min-cut's statistical specialness is measured against a **size-matched permutation null**
drawn from the candidate pool. On hotpot/gsm8k the pool is ~10–19 positions, so a random
size-k subset is not a strong adversary. NQ-long places the gold answer **deep in the document**
(≥1500 chars in; ~800–1000 model tokens of uncontaminated pre-span context), giving a pool of
**~99 positions** — a 5× harder null. If the neck were a re-description of "any important-looking
tokens," the enlarged-pool null would start qualifying here. It does not.

## Results

| family | scale | shard | n_valid | clean_acc | cut_found | narrow≤2 | mean cut size | mean n_ev | **mean pool** | null (enlarged) | null (control-only) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5 | 7B | 0 | 40 | 0.22 | 0.875 | 0.75 | **1.63** | 2.8 | **98.8** | 0.005 | **0.000** |
| Gemma2 | 9B | 0 | 40 | 0.27 | 0.750 | 0.70 | **1.40** | 2.8 | **98.8** | 0.006 | **0.000** |

_2 families (pre-norm + sandwich-norm geometries), 80 valid long-context cases._

- **Pool = 98.8 positions** — 5× the hotpot pool (~18), the intended large-pool regime.
- **Cross-family:** both Qwen2.5-7B (pre-norm) and Gemma2-9B (sandwich-norm) give a narrow neck
  (1.40–1.63) with control-only null 0.000 and enlarged-pool null ~0.005 — the result is not
  family-specific.
- **Cut stays narrow: 1.63 tokens**, narrow-≤2 rate 0.75, cut_found 0.875 — the neck does NOT
  widen as the candidate pool grows.
- **Still statistically special:** the size-matched **control-only null = 0.000** (a random
  same-size set of uncontaminated context positions never both rescues and severs), and even
  the harder **enlarged-pool null = 0.005** (≈1 in 200) — i.e. the cut beats a random size-k
  subset of the ~99-position pool ~99.5% of the time.
- clean_acc 0.22 is low (long-context extractive QA on real Wikipedia is hard, and the deep-
  answer filter selects harder cases), but the cut metrics are conditioned on clean-correct ∧
  scrub-harm, so this is a power/yield note, not a confound on the cut result.

## Interpretation

The narrow-neck + null-beating result is **not an artifact of a small candidate set**. Scaling
the pool 5× (from ~18 to ~99 real-text positions) leaves the cut size essentially unchanged
(~1.6 vs ext5's 1.3–1.8) and keeps the control-only null pinned at 0.000. This closes the
large-candidate-pool stress test flagged in §5d/§9 and is the strongest external-data evidence
that the evidence→answer bottleneck is a genuine narrow object, not a relabeling of "important
tokens."

## Reproduce

```bash
WS=experiments/directions/core_method_minimal_causal_cut_compiled_program
.venv/bin/python $WS/ext5_task_diversity.py --workspace $WS --task nq --model-key qwen_instruct_7b \
  --shards 0 --n-items 400 --max-valid 40 --n-null 12 --n-control 96 --max-cut 4 --tag ext5nq
# (repeat with --model-key gemma2_it_9b for the cross-family cell)
```
Artifacts: `custom_outputs/ext5nq_nq_<model>_shard0.csv`, `ext5nq_nq_<model>_summary.json`.
