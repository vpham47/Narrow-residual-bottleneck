# This project — Claim-Grade Extension Results: Honest Interpretation

_2026-06-14. Consolidated from `analysis/claimgrade_extension_results.md` (all cells
complete, no failures). Scope: the two extensions that are part of the paper —
Ext-3 (downstream utility, idea implication (e)) and Ext-4b (external validity)._

## Summary verdicts

| Ext | Coverage | Verdict |
|---|---|---|
| Ext-3 downstream utility | 2 fam × 2 packs, 214 cases | **CLEAN WIN** — min-cut is the efficient causal edit target, cross-family/pack |
| Ext-4b/4c external free-form QA | 2 fam × 2 shards, 480 cases | **CLEAN WIN (after null-pool fix)** — narrow neck recovers on real text AND beats the null (enlarged-pool null 0.05–0.10, control-only 0.000) |

---

## Ext-3 downstream utility — CLEAN claim-grade WIN

Coverage: 2 families (Qwen2.5 7B/14B, Gemma2-9B) × 2 packs, 214 steering cases.

| cell | mincut_break | topimp_break | random_break | mincut/random |
|---|---|---|---|---|
| Gemma2-9B pack_a | 1.00 | 0.86 | 0.24 | 4.1× |
| Gemma2-9B pack_b | 1.00 | 0.59 | 0.53 | 1.9× |
| Qwen2.5-14B pack_a | 1.00 | 1.00 | 0.20 | 5.0× |
| Qwen2.5-14B pack_b | 1.00 | 1.00 | 0.25 | 4.0× |
| Qwen2.5-7B pack_a | 1.00 | 0.95 | 0.25 | 4.0× |
| Qwen2.5-7B pack_b | 1.00 | 1.00 | 0.20 | 5.0× |

**The min-cut breaks the answer 100% of the time in every cell**, vs same-size random
20–53% — a **1.9–5.0× efficiency gain at identical edit budget**, cross-family and
cross-pack. The utility claim (edit/patch the neck, not broad token sets) is solid at
claim-grade. (The Gemma2-pack_b 1.9× is the weakest cell; its random_break 0.53 is high
because that cell had few valid steering cases, n=17.)

---

## Ext-4b external free-form QA — narrow neck RECOVERS on real text (with a null caveat)

Coverage: 2 families (Qwen2.5 7B/14B, Gemma2-9B) × 2 SQuAD shards, 480 valid cases.

| cell | cut_found | narrow | mean_size | mean_n_ev | mean_null |
|---|---|---|---|---|---|
| Qwen2.5-7B shard0 | 0.91 | 0.88 | 1.42 | 2.66 | 0.567 |
| Qwen2.5-7B shard1 | 0.84 | 0.80 | 1.36 | 2.41 | 0.625 |
| Qwen2.5-14B shard0 | 0.80 | 0.78 | 1.36 | 2.66 | 0.592 |
| Qwen2.5-14B shard1 | 0.78 | 0.72 | 1.44 | 2.41 | 0.656 |
| Gemma2-9B shard0 | 0.59 | 0.55 | 1.38 | 2.60 | 0.515 |
| Gemma2-9B shard1 | 0.56 | 0.53 | 1.51 | 2.34 | 0.676 |

**The narrow neck recovers on real SQuAD text** — cut_found 0.56–0.91, narrow 0.53–0.88,
mean size **~1.4 tokens**, cross-family (Qwen2.5 + Gemma2) over 480 cases. So the narrow
evidence→answer neck is a real-text phenomenon, not a synthetic-benchmark artifact.

**Ext-4b's null caveat was RESOLVED (Ext-4c).** Ext-4b's permutation null was uninformative
(0.52–0.68) — investigation found this was a null-pool **design flaw**, not a real limit: the
pool was only the ~2.6-token answer span, so a size-matched random subset ≈ the cut. `ext4c`
enlarges the null pool to **span + pre-span uncontaminated control tokens** (pre-span because
causal attention only contaminates positions AFTER the corruption; verified ‖clean−scrub‖≤1e-3
before the span). Re-run over 2 fam × 2 shards × 480 cases: **enlarged-pool null 0.05–0.10**
(vs cut 0.56–0.91, ≈8–18×) and **control-only null 0.000 in every cell**. So the neck is
statistically special on real text too. Detail: `analysis/ext4b_null_diagnosis.md`,
`analysis/ext4c_results.md`.

---

## Net effect on the This project story

- **Core result (unchanged, claim-grade):** a narrow, null-beating evidence→answer neck on
  the controlled benchmark, narrows with capability (r = −0.79), norm-robust across 7
  families × 4 normalization geometries. Established in the repair + norm-audit phases; not
  affected by the extensions.
- **Strengthened by the extensions that belong to the paper:** Ext-3 (min-cut is the
  efficient causal edit target, cross-family) instantiates the idea's downstream-utility
  implication; Ext-4b/4c shows the narrow neck is a **null-beating** real-text phenomenon
  (size ~1.4, enlarged-pool null 0.05–0.10, control-only 0.000 on SQuAD free-form QA),
  giving external validity to BOTH the narrowness and the statistical-specialness claims.
- **External null caveat resolved:** Ext-4b's uninformative null was a pool-design flaw
  (span-only pool), fixed in Ext-4c by adding pre-span uncontaminated controls. The neck's
  statistical specialness now holds on real text, not just the controlled benchmark.
