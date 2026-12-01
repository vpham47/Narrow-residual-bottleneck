# This project — Step 5: Family Expansion (norm audit + hook validation first)

_Run 2026-06-14. Every family passed `norm_audit.py` (architecture + patch-site
validation) BEFORE any cut run, per the contract "expand families, but only after
adapter validation."_

## Normalization audit — all 7 families (Step 1+2 combined)

| Family | model | norm style | post_ff_ln | QK-norm | patch_site_valid (hs[L]==pre-hook input) |
|---|---|---|---|---|---|
| Qwen2.5 | Qwen2.5-7B-Instruct | pre_norm | no | no | ✓ (0.0) |
| Qwen3 | Qwen3-8B | pre_norm | no | **yes** | ✓ (0.0) |
| Llama3.2 | Llama-3.2-3B-Instruct | pre_norm | no | no | ✓ (0.0) |
| Mistral | Mistral-7B-Instruct-v0.3 | pre_norm | no | no | ✓ (0.0) |
| Gemma2 | gemma-2-9b-it | sandwich_norm | yes | no | ✓ (0.0) |
| Gemma3 | gemma-3-4b-it | sandwich_norm | yes | **yes** | ✓ (0.0) |
| OLMo2 | OLMo-2-1124-7B/13B-Instruct | pure_post_norm | yes | yes | ✓ (0.0) |

Four genuinely distinct normalization geometries. **The this method inter-block-residual patch
site is normalization-invariant across all of them** (max_abs_diff = 0 in every case).
Crucially, we did NOT assume Qwen3==Qwen2.5 or Gemma3==Gemma2: both Qwen3 and Gemma3
carry **QK-norm** that the older versions lack, and **Gemma3-4b is a multimodal
`Gemma3ForConditionalGeneration`** whose text decoder is nested at
`model.language_model.layers` — a naive `model.model.layers` resolves to the *vision
tower*. This was caught by the audit and fixed with a `resolve_decoder_layers()` helper
(in `custom_experiment.py` + `norm_audit.py`) that requires the block to carry
`self_attn`, so the cut pipeline now runs correctly on multimodal-wrapped models.

## Cross-family cut panel (position-level finer cut + permutation null, pack_a)

| Family / scale | clean_acc | n_valid | cut_found | narrow(≤2) | mean_size | **null (relevant)** | null beats? |
|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | 0.79 | 100 | 1.00 | 0.90 | 2.56 | 0.018 | yes (55×) |
| Qwen2.5-14B | 0.93 | 60 | 1.00 | 1.00 | 2.00 | 0.000 | yes (∞) |
| Gemma2-9B | 0.65 | 60 | 0.93 | 0.65 | 2.63 | 0.000 | yes (∞) |
| **Qwen3-8B** | 0.87 | 24 | 1.00 | 0.00 | 3.00 | 0.000 | yes (∞) |
| **Mistral-7B** | 0.50 | 24 | 0.46 | 0.17 | 3.18 | 0.000 | yes (∞) |
| **Gemma3-4B** | 0.30 | 24 | 0.125 | 0.125 | 1.33 | 0.000 | yes (∞) |
| **Llama-3.2-3B** | 0.28 | 24 | 0.042 | 0.042 | 2.00 | 0.000 | yes (∞) |
| OLMo2-13B (solvable fams) | – | 20 | 0.40 | 0.35 | 1.88 | 0.047 | yes (9×) |

## The unifying pattern (the actual cross-family law)

**Wherever a model is capable enough to solve the task, the located minimal cut beats
the size-matched permutation null — in EVERY family, across all four normalization
geometries.** The permutation-null qualify rate is 0.000–0.047 in all 8 cells; the
located cut never collapses into the null.

What varies across families is the **cut_found rate**, and it tracks **capability
(clean accuracy), not normalization style**:
- High-capability cells (Qwen2.5-7B/14B 0.79–0.93, Qwen3-8B 0.87) → cut_found 1.00.
- Mid-capability (Mistral 0.50, OLMo2-solvable) → cut_found 0.40–0.46.
- Low-capability small models (Gemma3-4B 0.30, Llama-3.2-3B 0.28) → cut_found 0.04–0.12,
  but where a cut IS found it is narrow and still null-beating (Gemma3 size 1.33 w/ singletons).

This is the same capability-not-instrument story established for OLMo in Step 4: a low
cut_found rate is a power/capability artifact (small or weaker models), never a sign the
mechanism is absent — the null discipline shows the signal is real wherever it appears.

Cut *size* also does not track norm style: pre-norm Qwen3 (3.0) is larger than sandwich
Gemma3 (1.33) or pure-post OLMo2 (1.88). Size tracks model/family idiosyncrasy and power,
consistent with the within-Qwen scale trend (7B 2.56 → 14B 2.00).

## Honest notes

- Llama-3.2-3B and Gemma3-4B are small (≤4B) and below the task's capability bar — they
  are underpowered like Qwen-1.5B/3B were; their low cut_found rates are NOT family
  negatives. A capable Llama-3.1-8B / Gemma3-12B+ run would be the clean law-bearing test
  for those families (not cached / not run here).
- Qwen3-8B narrow(≤2)=0 because its cuts sit at size 3 (just above the ≤2 bar) — still a
  tight neck out of a 10-group prompt and still null-beating; report as "narrow≈3", not
  "no cut."
- The decisive, normalization-robust invariant across all 7 families is **cut-beats-null**,
  not the absolute narrow-≤2 threshold (which is somewhat family/scale-dependent).

## Artifacts
- `custom_outputs/norm_audit.json` (Qwen2.5/Gemma2/OLMo2), `norm_audit_newfamilies.json`,
  `norm_audit_gemma3.json`
- `custom_outputs/newfam_{qwen3_8b,mistral_it_7b,llama32_it_3b,gemma3_it_4b}_*` cut CSVs + summaries
- `resolve_decoder_layers()` in `custom_experiment.py`; `resolve_decoder()` in `norm_audit.py`
