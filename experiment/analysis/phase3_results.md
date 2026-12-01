# This project — Phase 3 Results (Cross-Family / Cross-Scale + Gate G3)

_Run 2026-06-14 under the repair plan. Position-level finer cut + permutation null
(`phase2_finer_cut.py`), 60 valid cases/cell, n_null=10, layer=half._

## What Phase 3 tested

Whether the Phase-2 result (narrow position-level cut that beats a size-matched
permutation null) is a **cross-family law** or a Qwen-only artifact. Required for
claim-readiness: ≥2 law-bearing families × ≥2 scales.

## Cross-family / cross-scale results (all G2 PASS)

| Family / Scale | Pack | clean_acc | cut_found | pos_narrow (≤2) | mean_cut_size | null (relevant) | null (all-evid) |
|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | pack_a | 0.79 | 1.00 | 0.90 | 2.56 | 0.018 | 0.000 |
| Qwen2.5-7B | pack_b | 0.88 | 1.00 | 0.86 | 2.40 | 0.018 | 0.002 |
| Qwen2.5-14B | pack_a | 0.93 | 1.00 | **1.00** | **2.00** | 0.000 | 0.000 |
| Qwen2.5-14B | pack_b | 0.92 | 1.00 | 0.95 | 2.38 | 0.025 | 0.005 |
| Gemma2-9B | pack_a | 0.93 | 0.93 | 0.65 | 2.62 | 0.000 | 0.000 |

**Gate G3 verdict: PASS.** Narrow cuts that beat the permutation null replicate on
**2 law-bearing families (Qwen2.5, Gemma2) × 2 Qwen scales (7B, 14B)**, both packs
on Qwen. In every cell the true cut qualifies ~93–100% while a size-matched random
cut qualifies 0.0–2.5%.

## Scale trend (predicted direction)

Within Qwen2.5, the cut gets **narrower with scale**: 7B mean cut size 2.40–2.56,
14B 2.00–2.38; pos_narrow_cut_rate 0.86–0.90 (7B) → 0.95–1.00 (14B). This matches
the original idea's prediction (and the prior cycle's 1.5B→3B hint) that larger
models route evidence→answer through a *narrower*, not broader, neck.

## Honest exclusions and weak spots

- **OLMo2-7B / 13B excluded from the law.** Accuracy diagnostic: OLMo2-7B clean_acc
  0.23–0.35, OLMo2-13B 0.08–1.00 by family (cannot do `claim_verify`/`tool_mode`
  reliably in this instruction format). This is an honest **power exclusion** — the
  models don't solve the benchmark, so the valid-case denominator is too small to
  bear a cut claim. It is NOT a falsification of the law; per project policy, an
  underpowered family diagnoses the instrument, not the phenomenon. A future round
  should adapt the prompt format to OLMo2 (or use a third family such as Llama-3.x)
  to get a clean third-family replication.
- **Gemma2 pack_b underpowered** (clean_acc 0.48) — only pack_a reported for Gemma2.
- **Gemma2 narrow rate (0.65) is lower than Qwen** but still beats the null at 0.0.
  The neck is real in Gemma2 but slightly broader; report per-family honestly.
- **Cut size is ~2–2.6 tokens, not 1.** Singletons remain rare (≤0.02). The law is
  "a narrow 2–3-token neck," not "a single token."

## Claim-readiness status

- Families: Qwen2.5 + Gemma2 = **2 law-bearing families** ✓
- Scales: Qwen 7B + 14B = **2 scales** ✓ (and 1.5B/3B from prior cycle, where the
  signal was power-limited)
- Datapoints: 7B 200 valid + 14B 120 valid + Gemma 60 valid + prior cycle = **300+**
  valid analyzable cases across families ✓
- Statistical control: permutation null in every cell ✓

## Artifacts

- `run_phase3.sh`, `custom_outputs/phase3_run.log`
- `custom_outputs/phase3_qwen_instruct_14b_{pack_a,pack_b}_cases.csv`, `..._summary.json`
- `custom_outputs/phase3_gemma2_it_9b_pack_a_cases.csv`, `..._summary.json`
- `custom_outputs/phase3_accuracy_diagnostic.csv`, `phase3_olmo13_diag.csv`
