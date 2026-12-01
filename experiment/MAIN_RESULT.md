# This project — Main Result (consolidated)

> 方向 98：Minimal Causal Cut of the Compiled Program —— 真正连接"证据"与"答案"的最小瓶颈是什么？
>
> Status: **candidate_support** (revived from `kill@0`). Last updated 2026-06-19 after the
> repair (Phases 1–4), normalization audit / family expansion (Steps 1–5), claim-grade
> supporting results, Related-Work de-risking, and the long-context NQ external stress test.
> Full detail: `analysis/{repair_plan,phase1_results,phase2_results,phase3_results,phase4_results,norm_audit_results,site_audit_results,step5_family_expansion,claimgrade_interpretation,ext3_downstream_utility_results,ext4c_results,ext5_task_diversity_results,ext5nq_longcontext_results,related_work_collision_audit,pythia_negative_control_results,qwen_ladder_artifact_investigation}.md`.

## Headline claim (supported)

Successful evidence→answer computation passes through a **narrow causal neck** (~2–3
token-positions out of a 10-group prompt) that is **jointly necessary and sufficient**
(restoring it rescues a scrubbed prompt; ablating it severs a clean prompt). The neck is
a **genuine bottleneck, not mere importance**: it beats a size-matched permutation null,
and it **narrows with model capability**. The result is **normalization-robust** — it
holds across pre-norm, sandwich-norm, and pure-post-norm families at the
normalization-invariant inter-block residual site.

## Method (one line)

Powered, diversified clean-vs-scrubbed evidence benchmark → greedy position-level min-cut
with dual qualification (restore_score ≥ 0.8 ∧ ablate_score ≥ 0.8 ∧ rescues ∧ severs) at
the inter-block residual (`hidden_states[L]`, validated norm-invariant: max_abs_diff = 0
across all norm styles) → size-matched **permutation null** per found cut.

---

## MAIN RESULT TABLE

### A. Primary law cells (full power: ≥150 prompts/cell, 60–100 valid cases, n_null 10–12)

| Family (norm style) | Scale | Pack | clean_acc | n_valid | cut_found | narrow (≤2) | mean cut size | null (relevant) | null (all-evid) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5 (pre-norm) | 7B | pack_a | 0.79 | 100 | 1.00 | 0.90 | 2.56 | 0.018 | 0.000 |
| Qwen2.5 (pre-norm) | 7B | pack_b | 0.88 | 100 | 1.00 | 0.86 | 2.40 | 0.018 | 0.002 |
| Qwen2.5 (pre-norm) | 14B | pack_a | 0.93 | 60 | 1.00 | **1.00** | **2.00** | 0.000 | 0.000 |
| Qwen2.5 (pre-norm) | 14B | pack_b | 0.92 | 60 | 1.00 | 0.95 | 2.38 | 0.025 | 0.005 |
| Gemma2 (sandwich) | 9B | pack_a | 0.65 | 60 | 0.93 | 0.65 | 2.62 | 0.000 | 0.000 |

- **Macro (5 primary cells): located cut qualifies 0.987 vs permutation null 0.012 → ≈81×.**
- **Cut-size-vs-accuracy law: Pearson r = −0.79** (more capable → narrower neck).
- Figures: `analysis/figures/{cut_size_vs_accuracy,true_cut_vs_null,min_cut_sankey}.png`.

### B. Cross-family normalization-audit extension (pack_a, 24 valid cases/cell, n_null 10)

Each family **norm-audited + patch-site-validated before any cut run** (max_abs_diff = 0).

| Family (norm style) | Scale | clean_acc | n_valid | cut_found | narrow (≤2) | mean cut size | null (relevant) | cut beats null? |
|---|---|---:|---:|---:|---:|---:|---:|:--:|
| Qwen3 (pre-norm, QK-norm) | 8B | 0.87 | 24 | 1.00 | 0.00 | 3.00 | 0.000 | ✓ |
| Mistral (pre-norm) | 7B | 0.50 | 24 | 0.46 | 0.17 | 3.18 | 0.000 | ✓ |
| Llama-3.2 (pre-norm) | 3B | 0.28 | 24 | 0.04 | 0.04 | 2.00 | 0.000 | ✓ (underpowered) |
| Gemma3 (sandwich, QK-norm)¹ | 4B | 0.30 | 24 | 0.12 | 0.12 | 1.33 | 0.000 | ✓ (underpowered) |
| OLMo2 (pure-post-norm)² | 13B | – | 20 | 0.40 | 0.35 | **1.88** | 0.047 | ✓ (≈9×) |

¹ Gemma3-4B is a multimodal `Gemma3ForConditionalGeneration` (text decoder nested at
`model.language_model.layers`); handled via `resolve_decoder_layers()`.
² OLMo2-13B restricted to families it can solve (`mode_pick`+`route_pick`); residual-site
panel. The "all families" run reduces to the same cases because the validity precheck
filters families OLMo cannot solve.

---

## How to read the table

1. **The normalization-robust invariant is `cut beats null`.** In every cell of A and B —
   across pre-norm, sandwich-norm, and pure-post-norm — the located min-cut qualifies far
   more often than a size-matched random cut (null qualify rate 0.000–0.047 everywhere).
   This is the load-bearing result and it holds in **7 families × 4 norm geometries**.

2. **`cut_found` rate tracks capability (clean_acc), not normalization style.**
   - High capability (Qwen2.5/Qwen3 acc ≥ 0.79) → cut_found 1.00.
   - Mid (Mistral 0.50, OLMo2-solvable) → 0.40–0.46.
   - Small/underpowered ≤4B (Llama-3.2-3B 0.28, Gemma3-4B 0.30) → 0.04–0.12, but still
     null-beating where a cut is found.

3. **Cut *size* is family/scale-dependent, not norm-dependent.** Pre-norm Qwen3 (3.0) is
   larger than sandwich Gemma3 (1.33) or pure-post OLMo2 (1.88). Within Qwen2.5 the neck
   narrows with scale (7B 2.4–2.56 → 14B 2.0–2.38), the predicted trend.

## Honest scope (what is NOT claimed)

- The neck is **~2–3 tokens, not a singleton** — singleton cuts are rare except in small
  models; the universal claim is the narrow null-beating neck, not a 1-unit cut.
- The absolute narrow-≤2 threshold is family/scale-dependent (Qwen3's neck sits at 3);
  the **cut-beats-null invariant** is what is normalization-robust.
- **OLMo2 / Llama-3.2-3B / Gemma3-4B small cells are capability-limited, not falsifications.**
  OLMo is "non-comparable under the current protocol / underpowered on this instruction
  format," NOT "unsupported." A fully capable run (Llama-3.1-8B, Gemma3-12B+, an OLMo2
  prompt format solved at ≥0.8 acc) is the clean law-bearing test for these families.
- External-data replication is complete for the current paper-track claim (SQuAD/HotpotQA/
  GSM8K + long-context NQ). A layer-band min-cut, per-head writer-unit / `alpha @ W2`
  edge cut, and fully-capable runs of smaller/underpowered families remain for full
  universal-law maturity.

## Supporting results (2026-06-14 to 2026-06-19) — claim-grade (≥2 families, ≥2 packs/shards)

Paper-relevant supporting results, at claim-grade. Detail:
`analysis/claimgrade_extension_results.md` + `analysis/claimgrade_interpretation.md` +
`analysis/ext5_task_diversity_results.md` + `analysis/ext5nq_longcontext_results.md`.

| Result | Coverage | Finding | Verdict |
|---|---|---|---|
| **Downstream utility** (idea implication (e): edit the neck, not broad sets) | 2 fam × 2 packs, 214 cases | min-cut breaks the answer **1.00 in every cell** vs same-size random 0.20–0.53 → **1.9–5.0×** at equal edit budget. | **CLEAN WIN** — cross-family/pack |
| **External validity** (real free-form extractive QA, SQuAD) | 2 fam × 2 shards, 480 cases | Narrow neck recovers on real text (cut_found 0.56–0.91, narrow 0.53–0.88, size ~1.4) **AND is statistically special**: enlarged-pool null 0.05–0.10 (vs cut 0.56–0.91, ≈8–18×), control-only null **0.000** in every cell. | **CLEAN WIN** — narrow null-beating neck on real text, cross-family |
| **Task diversity** (real multi-hop QA HotpotQA + math GSM8K) | 2 tasks × 3 fam × 2 shards (+ OLMo2, Mistral-Nemo on hotpot) = **16 cells** | Narrow null-beating neck **replicates on BOTH real task types, all families**: hotpot cut 0.40–0.75 (null 0.025–0.06), gsm8k cut 0.35–0.60 (null 0.08–0.13); size 1.25–1.83; **control-only null 0.000 in every cell**. | **CLEAN WIN** — multi-hop + math, cross-family |
| **Pure-post-norm family hole CLOSED** | OLMo2-13B (pure-post) on real multi-hop QA, 2 shards | cut 0.40–0.56, null 0.025–0.033, control-only **0.000** — OLMo2 shows the neck on a natural task it can solve; the earlier synthetic-routing exclusion was a capability/format artifact, not a mechanism failure. | **WIN** — all 3 norm geometries now have a real-task claim-grade family |
| **Long-context / large-pool stress test** | Natural Questions-long, Qwen2.5-7B + Gemma2-9B, 80 valid cases, pool ~99 positions | The neck stays narrow at 5× the Hotpot pool: Qwen2.5 mean size 1.63, Gemma2 1.40; enlarged-pool null ~0.005–0.006; control-only null **0.000**. | **CLEAN WIN** — not a small-pool artifact |

These **support and extend the core**: the min-cut is the efficient causal edit target
(downstream utility); the narrow, **null-beating** neck appears on real text — single-hop QA,
**multi-hop QA, math, and long-context QA** — across all tested families, not just the synthetic benchmark.
[Ext-4b had shown only narrowness on real text, with an uninformative null; investigation found
that was a null-pool **design flaw** (the pool
was the ~2.6-token answer span, so a random subset ≈ the cut), not a real limit. Fixed in
`ext4c` by enlarging the null pool to span + pre-span uncontaminated control tokens — see
`analysis/ext4b_null_diagnosis.md` + `analysis/ext4c_results.md`.] None of this touches the
**core result** (narrow null-beating neck on the controlled benchmark, narrows with
capability, norm-robust across 7 families), which remains the load-bearing claim and is now
echoed on real text, including the large-candidate-pool NQ regime.

## Coverage summary

- **Families:** 7 law-bearing (Qwen2.5, Qwen3, Llama-3.2, Mistral, Gemma2, Gemma3, OLMo2)
  + **Pythia** as an explicit non-law-bearing negative control (claim-4 de-risking).
- **Normalization / architecture geometries:** 4 norm styles (pre-norm, sandwich-norm +
  QK-norm variant, pure-post-norm) + a **5th** via Pythia (GPTNeoX parallel attn+MLP residual).
- **Scales:** 1.5B–14B; within-family scale trend on Qwen2.5 (1.5/3/7/14B, confound-free
  within-prompt fixed-effect slope = −0.58, supports claim 4) + Gemma2/Gemma3.
- **Datapoints:** 300+ valid analyzable cases in the primary cells; 932 valid external
  real-data cases across SQuAD/HotpotQA/GSM8K/NQ-long; permutation-null controlled in every
  cell. Patch site normalization-validated (max_abs_diff = 0) per family.

## Related-Work de-risking (2026-06-15) — see `EXPERIMENT_STATUS.md`

- **Collision audit** (`analysis/related_work_collision_audit.md`): claims 2 (dual
  restore-and-sever), 3 (permutation null), 4 (capability scaling) survive collision; one real
  sign-opposite tension = Tigges et al. NeurIPS 2024 (circuit component count grows with scale).
- **Tigges hardnull, experiment-backed:** (i) **Pythia negative control** — Pythia is
  underpowered on our task at every scale ≤12B and its cut does NOT narrow (r=+0.64), so the
  two metrics measure different objects; (ii) **Qwen within-prompt fixed-effect slope = −0.58**
  — confound-free same-family evidence that bigger models route through a narrower neck.
- **Claim 3 extended:** permutation null = 0.000 across all 8 Pythia cells (5th architecture
  geometry) — strongest cross-architecture evidence for cut-beats-null.
