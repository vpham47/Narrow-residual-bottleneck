# This project Custom Analysis

Final headline status: **candidate_support** (revived from prior `kill@0`).

## The result in one paragraph

Successful evidence→answer computation passes through a narrow causal neck (~2–3
token-positions out of a 10-group prompt) that is **jointly necessary and
sufficient** — restoring it rescues a scrubbed prompt and ablating it severs a clean
prompt. The neck is statistically special: the greedily located min-cut qualifies as
a dual cut ~99% of the time, while a **size-matched random** set of evidence tokens
qualifies only ~1.2% (≈81× separation). The neck **narrows with model capability**
(cut-size-vs-accuracy Pearson r = −0.79; Qwen2.5-14B reaches a clean 2.0-token neck).
This replicates across Qwen2.5 (7B, 14B) and Gemma2 (9B), both lexical packs on Qwen,
on 300+ valid analyzable cases.

## How this differs from the prior cycle

- **revision1 (prior):** dual sufficient-and-necessary group cut instead of one-sided
  importance — kept.
- **revision2 (prior):** subset search restricted to family-relevant groups — kept.
- **revision3 (this repair):** fixed the power leak (7B/14B models + a diversified
  generator that produces ~60 unique configs/family instead of 6), moved from a
  single-layer token-**group** swap to a **position-level greedy min-cut**, and added
  a **size-matched permutation null** plus cross-family/cross-scale replication.

## Honest limits

- The neck is ~2–3 tokens, **not a single token** (singleton rate ≤0.02).
- Position-level residual cut, single layer (`half`); per-head writer-unit cut and a
  layer-band search are the next refinements.
- Synthetic benchmark, 2 families (Qwen2.5, Gemma2); OLMo2 underpowered on this
  format. Third family + external data pending for a universal-law claim.
- Failure standard still applies: this is candidate-support, not an established
  universal law; the open items above are stated plainly rather than smoothed over.
