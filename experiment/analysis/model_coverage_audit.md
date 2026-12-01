# This project — Model-Family Coverage Audit (what we used, at what strength)

_2026-06-14. Honest accounting: "ran norm-audit" ≠ "entered claim-grade causal line"._

## The 7 families (all in MODEL_SPECS, all norm-audited)

| Family | norm style | post_ff_ln | QK-norm | norm-audit (patch-site) | claim-grade causal cut | strength |
|---|---|---|---|---|---|---|
| Qwen2.5 (7B,14B) | pre | no | no | ✅ valid (diff=0) | ✅ Phase2/3, 60–100 valid/cell, 2 packs | **claim-grade** |
| Gemma2 (9B) | sandwich | yes | no | ✅ valid | ✅ Phase3, 2 packs | **claim-grade** |
| Qwen3 (8B,14B) | pre | no | **yes** | ✅ valid | ⏳ ext5 matrix (in progress) | pilot → claim-grade |
| Mistral-v0.3 (7B) | pre | no | no | ✅ valid | pilot only (24 valid; acc 0.50) | pilot |
| Gemma3 (4B) | sandwich | yes | **yes** | ✅ valid (multimodal-wrapped) | pilot only (24 valid; acc 0.30, small) | pilot/underpowered |
| Llama-3.2 (3B) | pre | no | no | ✅ valid | pilot only (24 valid; acc 0.28, small) | underpowered |
| OLMo2 (7B,13B) | pure-post | yes | yes | ✅ valid | site-audit only (20 valid, solvable fams) | capability-limited |

## The honest coverage picture (per normalization geometry) — UPDATED 2026-06-15

The "cut-beats-null across 7 families × 4 norm geometries" claim is established at the
**norm-audit / patch-site level** (all 7 valid, diff=0). At **claim-grade causal strength on
real tasks** (HotpotQA multi-hop QA, 50–60 valid/shard, 2 shards), coverage is now:

| norm geometry | claim-grade families (real-task, null-beating) | status |
|---|---|---|
| pre-norm | Qwen2.5 ✅, Qwen3 ✅ (+QK-norm), Mistral-Nemo ✅ (shard0; shard1 finishing) | **strong** |
| sandwich-norm | Gemma2 ✅ | 1 strong (Gemma3-4B too small; Gemma3-12B+ would add a 2nd) |
| pure-post-norm | **OLMo2 ✅** — closed the hole | **resolved** |

**Pure-post hole CLOSED.** OLMo2-13B (pure-post) on real multi-hop QA: cut_found 0.40–0.56,
size 1.55–1.75, enlarged-pool null 0.025–0.033, **control-only null 0.000 both shards**. So
when given a natural task it can solve (HotpotQA), OLMo2 shows the same narrow null-beating
neck — the earlier synthetic-routing exclusion was a capability/format artifact (OLMo2 can't
do the synthetic routing format), NOT a pure-post mechanism failure. All 3 norm geometries now
have a claim-grade family with real-task null-beating evidence.

## Expansion plan (this cycle)

1. **Qwen3-8B → claim-grade** (cached, acc 0.87): adds a 2nd pre-norm family AND tests the
   QK-norm variant. Running now in the ext5 task-diversity matrix.
2. **pure-post hole (OLMo2):** attempt a prompt format OLMo2-13B can solve at ≥0.8 acc; if it
   works, run claim-grade; if not, record an honest "pure-post under-tested" scope note (NOT a
   negative — OLMo2's patch site is norm-validated identical; it is a capability limit).
3. **pre-norm width:** Mistral-Nemo (cached, stronger than 7B-v0.3) and/or Llama-3.1-8B
   (download) as additional pre-norm families.

## Available-but-unused cached models worth considering

- `Qwen/Qwen3-14B`, `Qwen/Qwen3-32B` (more Qwen3 scales)
- `mistralai/Mistral-Nemo-Instruct-2407` (stronger Mistral, pre-norm)
- `google/gemma-2-27b-it` (larger Gemma2 — same family though)
- `allenai/OLMo-2-0325-32B-Instruct` (largest OLMo2 — best shot at a capable pure-post family)
- not cached: Llama-3.1-8B-Instruct (would need download)
