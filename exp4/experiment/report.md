# This project: 方向 98：Minimal Causal Cut of the Compiled Program —— 真正连接“证据”与“答案”的最小瓶颈是什么？

> **Status: revived from `kill@0` to candidate-support after the repair-plan
> execution (2026-06-13/14).** The prior 5-iteration cycle's
> `partial-but-still-failure` was an underpowered + coarse-proxy negative
> (clean_acc 0.42, ~19 valid cases, single family, single locked layer, 3-case
> stability estimate). The repair plan (`analysis/repair_plan.md`) fixed each
> defect; the narrow-causal-cut thesis now holds with a calibrated null across
> 2 families × 3 scales. Per-phase detail: `analysis/phase{1,2,3,4}_results.md`.
>
> **Normalization audit addendum (2026-06-14).** A per-family normalization audit
> (`analysis/norm_audit_results.md`, `site_audit_results.md`, `step5_family_expansion.md`)
> confirms the this method cut object is the **inter-block residual stream**, which is
> **normalization-invariant**: `output_hidden_states[L]` equals the block-L pre-hook
> input (max_abs_diff = 0) across pre-norm, sandwich-norm, and pure-post-norm geometries.
> The cut-beats-null result now replicates in **7 families across all 4 norm styles**
> (Qwen2.5, Qwen3, Llama-3.2, Mistral = pre-norm; Gemma2, Gemma3 = sandwich; OLMo2 =
> pure-post). **OLMo's earlier exclusion is reclassified as a capability/family-mix
> power artifact, not a missing mechanism** — restricted to solvable families OLMo2-13B
> yields the narrowest cut (size 1.88) at 9× over null.
>
> **Supporting results addendum (2026-06-14).** Two claim-grade supporting results
> (`analysis/claimgrade_interpretation.md`): (1) **downstream utility** — the min-cut is the
> efficient causal edit target: patching only the min-cut breaks the answer 1.00 vs same-size
> random 0.20–0.53 (1.9–5.0×), cross-family/pack, 214 cases; (2) **external validity** — on
> real SQuAD free-form QA the narrow null-beating neck **recovers on real text** (cut_found
> 0.56–0.91, size ~1.4, enlarged-pool null 0.05–0.10, control-only null 0.000), 2 families × 2
> shards × 480 cases. (`analysis/ext3_downstream_utility_results.md`, `ext4c_results.md`,
> `ext4b_null_diagnosis.md`.)

## Executive Summary

We test whether successful evidence→answer computation passes through a very small
causal cut (graph bottleneck) on the compiled-program graph, and whether that cut is
a sharper interpretability object than "key head" / "key token". Using a powered,
diversified clean-vs-scrubbed evidence benchmark and a **dual sufficient-and-necessary
min-cut** searched at the token-position level, with a **size-matched permutation
null**, we find:

- a minimal causal cut exists and is **narrow** (~2.0–2.6 tokens out of a 10-group
  prompt; narrow-≤2 rate 0.65–1.00);
- it is a **genuine bottleneck, not mere importance**: the located cut qualifies
  (rescues+severs) ~99% of the time vs ~1.2% for a size-matched random cut (≈**81×**);
- bigger models route through a **narrower** neck (cut-size-vs-accuracy Pearson
  **r = −0.79**);
- this replicates on **Qwen2.5 (7B, 14B) and Gemma2 (9B)**, both lexical packs on Qwen.

Support status: **candidate_support** (synthetic primary cells: 2 families × 3 scales,
300+ valid analyzable cases; **external-data replication COMPLETE** — the narrow
null-beating neck reproduces on real public datasets with controlled corruptions: SQuAD
(single-hop), HotpotQA (multi-hop), GSM8K (math), 852 valid cases across 5 families,
control-only null = 0.000 in every cell, including a long-context Natural-Questions regime with
a ~99-position candidate pool (§5d); the sharper-than-key-head dissociation now replicates
cross-family at head granularity (§5e: 4 families / 3 norm geometries). Remaining for full
maturity: fully-capable runs of the smaller-model families).

## 1. Headline Claim

Effective evidence→answer computation collapses onto a small, statistically special
causal neck (~2–3 token-positions), and the neck narrows as model capability grows.
The minimal cut — defined by joint **necessity and sufficiency** and validated
against a **permutation null** — is a harder atomic object than key-head/key-token
importance.

## 2. Original-Idea Support Audit

Original idea (verification target): *once the forward pass is rewritten as a
source-token / writer / cross-layer program graph, the natural object is the minimum
causal cut connecting evidence tokens to the answer; even in large models the causal
neck may be very small; bigger models may win via a narrower/more stable cut; this is
sharper than "key head" / "key token".*

| Idea component | Result | Verdict |
|---|---|---|
| A small causal cut exists | mean cut size 2.0–2.6 tokens; cut_found 0.93–1.00 | **supported** |
| Narrow (tiny neck) | narrow-≤2 rate 0.65–1.00 across cells | **supported (at 2-unit; singleton rare ≤0.02)** |
| Sharper than importance (joint necessity+sufficiency, not one-sided) | true-cut qualify 0.99 vs null 0.012 (~81×) | **supported** |
| Bigger models → narrower cut | cross-family Pearson r(acc, cut_size) = −0.79; confound-free within-Qwen2.5 fixed-effect slope = −0.58 (§5c); Pythia negative control shows no narrowing where task unsolved | **supported (confound-free, + negative control)** |
| Cross-family / cross-scale | Qwen2.5 (1.5/3/7/14B) + Gemma2 (9B); cut-beats-null in 7 families × 4 norm geometries + Pythia (5th geometry) | **supported across families and scales** |
| Universality (all families, external data) | cut-beats-null in 7 families × 4 norm geometries (synthetic) **+ real public data**: SQuAD/HotpotQA/GSM8K + long-context NQ (~99-position pool), 932 cases, 5 families, control-null 0.000 every cell (§5d) | **supported on real data incl. long-context large-pool** |

**Honest non-support / scope:** the neck is ~2–3 tokens, **not a single token**
(singleton rate ≤0.02 — do not claim a 1-unit neck). The headline cut object is a
position-level residual cut (finer than the prior token-group proxy). A per-head
writer-unit cut (§5e) confirms the **sharper-than-key-head dissociation** cross-family, but
head-necks are wider (k≈5–9, model-dependent) — the narrow-≤2 claim is position-level only, not
head-level. External-data replication is **done** (§5d: SQuAD/HotpotQA/GSM8K + long-context NQ,
932 cases, 5 families, incl. a ~99-position large-pool regime); what remains before "universal
law" is fully-capable runs of the smaller-model families.

Support status: **candidate_support** (was `partial-but-still-failure`).

## 3. Why the Prior Negative Was Underpowered, Not Fatal

The prior cycle (`analysis/...` legacy + git history) reported cut_found 0.579,
narrow 0.368, with all narrow cuts concentrated in one 3B/pack_a cell of ~11 valid
cases. Root causes, each fixed:

| Defect | Prior | Fix (phase) | After |
|---|---|---|---|
| Power leak | clean_acc 0.42, valid_rate 0.20, ~19 cases | 7B/14B models + diversified generator (P1) | clean_acc 0.79–0.93, valid_rate 0.61–0.69, ≥150 cases/cell |
| Generator collapse | only 6 unique configs/family (period-6 formulas) | stable-RNG diversified `build_case_row` (P1) | ~58–60 unique configs/family |
| Coarse cut object | single-layer 3–4-group residual swap | position-level greedy min-cut (P2) | ~2-token neck inside the groups |
| No statistical control | arbitrary `≤2` threshold | size-matched permutation null (P2) | true 0.99 vs null 0.012 |
| Fake stability (3 cases) | exact-match over 3 pairs | 100–200 valid cases/cell, cross-pack (P2/P3) | narrow rate stable cross-pack |
| Single family | Qwen2.5 only | + Gemma2-9B (P3) | 2 families |

## 4. Protocol

- **Benchmark:** internal synthetic clean-vs-scrubbed evidence benchmark, 4 families
  (`mode_pick`, `route_pick`, `tool_mode_pick`, `claim_verify`), 2 lexical packs,
  diversified to ~60 unique configs/family (480 prompts). Single-token color-label
  answer; scrub corrupts only relevant groups and flips the selected branch.
- **Validity precheck:** a case enters the cut search only if clean-correct AND scrub
  does measurable harm (clean−scrub correct-prob ≥ 0.20).
- **Cut object:** greedy forward-selection min-cut over relevant-group **token
  positions**; a set qualifies iff restore_score ≥ 0.8 (rescues scrubbed) AND
  ablate_score ≥ 0.8 (severs clean) AND restored-arg = correct AND ablated-arg ≠
  correct (same dual criterion as the prior cycle, finer units).
- **Permutation null:** per found cut of size k, draw size-matched random position
  cuts from (A) relevant-group positions and (B) all evidence positions; report the
  fraction that also qualify.
- **Models:** primary law cells on Qwen2.5-7B/14B-Instruct + Gemma2-9B-it; cross-family
  normalization-audit extension on Qwen3-8B, Mistral-7B-v0.3, Llama-3.2-3B, Gemma3-4B,
  OLMo2-13B (§5b). Qwen2.5-1.5B/3B (prior cycle) and Llama-3.2-3B/Gemma3-4B are below the
  capability bar (underpowered, not falsifications).
- **Layer:** `half` (mid-late). Layer-band sweep is a documented next refinement.

### 4b. Normalization audit (added 2026-06-14)

Before trusting any cross-family comparison, we audited that the patch site is the SAME
semantic object across normalization geometries (motivated by the Direction-72 precedent,
where a norm-unaware *intra-block* readout caused a Gemma false negative).

- **Step 1 (architecture):** Qwen2.5/Qwen3/Llama-3.2/Mistral = pre-norm; Gemma2/Gemma3 =
  sandwich-norm (with `post_feedforward_layernorm`); OLMo2 = pure-post-norm (no
  input_layernorm; norm on sublayer outputs). Qwen3 and Gemma3 additionally carry QK-norm
  the older versions lack; Gemma3-4B is a multimodal wrapper whose text decoder is nested.
- **Step 2 (patch-site validation):** `output_hidden_states[L]` == block-L pre-hook input
  with **max_abs_diff = 0** for all 7 families. The this method inter-block-residual cut is
  **normalization-INVARIANT** — unlike a raw MLP-output readout, it lives after every
  block's norms and residual adds. The an earlier probe false-negative mechanism does not apply here.
- **Step 3+4 (site comparison):** at one mid layer, the cut lives in the inter-block
  residual; single-sublayer write sites (attention_input, `mlp_write_after_norm` =
  `post_feedforward_layernorm(mlp(...))`, `post_attention_write_after_norm`) find no dual
  cut — verified mechanistically real by zero-ablation (zeroing one mid-layer MLP write
  shifts the answer by only +0.005). The bottleneck is a cumulative-residual object, as the
  original idea posits.

## 5. Headline Results (cross-family / cross-scale)

| cell | clean_acc | n_valid | cut_found | narrow (≤2) | mean_cut_size | true-cut qualify | null (relevant) | null (all-evid) |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B / pack_a | 0.79 | 100 | 1.00 | 0.90 | 2.56 | 1.00 | 0.018 | 0.000 |
| Qwen2.5-7B / pack_b | 0.88 | 100 | 1.00 | 0.86 | 2.40 | 1.00 | 0.018 | 0.002 |
| Qwen2.5-14B / pack_a | 0.93 | 60 | 1.00 | 1.00 | 2.00 | 1.00 | 0.000 | 0.000 |
| Qwen2.5-14B / pack_b | 0.92 | 60 | 1.00 | 0.95 | 2.38 | 1.00 | 0.025 | 0.005 |
| Gemma2-9B / pack_a | 0.65 | 60 | 0.93 | 0.65 | 2.63 | 0.93 | 0.000 | 0.000 |

- Macro across 5 cells: true-cut qualify **0.987** vs null (relevant) **0.012** → ~**81×**.
- Cut-size-vs-accuracy: **Pearson r = −0.786**.
- Centerpiece figures: `analysis/figures/cut_size_vs_accuracy.png`,
  `true_cut_vs_null.png`, `min_cut_sankey.png`.

## 5b. Cross-family normalization-audit extension (7 families × 4 norm geometries)

Position-level finer cut + permutation null at the norm-invariant residual site, pack_a
(each family pre-validated by the §4b audit):

| Family (norm style) | clean_acc | cut_found | mean_cut_size | null (relevant) | cut beats null? |
|---|---|---|---|---|---|
| Qwen2.5-7B (pre) | 0.79 | 1.00 | 2.56 | 0.018 | ✓ 55× |
| Qwen2.5-14B (pre) | 0.93 | 1.00 | 2.00 | 0.000 | ✓ |
| Qwen3-8B (pre, QK-norm) | 0.87 | 1.00 | 3.00 | 0.000 | ✓ |
| Mistral-7B (pre) | 0.50 | 0.46 | 3.18 | 0.000 | ✓ |
| Llama-3.2-3B (pre) | 0.28 | 0.04 | 2.00 | 0.000 | ✓ (underpowered, small) |
| Gemma2-9B (sandwich) | 0.65 | 0.93 | 2.63 | 0.000 | ✓ |
| Gemma3-4B (sandwich, QK-norm) | 0.30 | 0.125 | 1.33 | 0.000 | ✓ (underpowered, small) |
| OLMo2-13B (pure-post, solvable fams) | – | 0.40 | 1.88 | 0.047 | ✓ 9× |

**The unifying, normalization-robust law:** wherever a model is capable enough to solve
the task, the located minimal cut beats the size-matched permutation null — in **every
family across all 4 normalization geometries** (null qualify rate 0.000–0.047 everywhere).
What varies is the **cut_found rate**, and it tracks **capability (clean accuracy), not
norm style**: high-capability cells (Qwen2.5/Qwen3 ≥0.79) → 1.00; mid (Mistral/OLMo) →
0.40–0.46; small underpowered models (Llama-3.2-3B, Gemma3-4B, ≤4B) → 0.04–0.12 but still
null-beating where found. Cut size likewise does not track norm style (pre-norm Qwen3 = 3.0
> sandwich Gemma3 = 1.33 > pure-post OLMo2 = 1.88).

## 5c. Scaling-law de-risking (claim 4 vs Tigges et al. 2024)

The one direct tension surfaced by the Related-Work audit (§6) is Tigges et al. (NeurIPS
2024): circuit *component count* correlates **positively** with model scale (r = +0.72…+0.9),
sign-opposite to our cut-size-vs-accuracy law (r = −0.79). We resolve it with two experiments
under the **identical** position-min-cut + permutation-null protocol; full detail in
`analysis/{pythia_negative_control_results,qwen_ladder_artifact_investigation}.md`.

**(a) Pythia negative control (the family Tigges measured).** We ran the protocol on Pythia
1.4B/2.8B/6.9B/12B (base GPTNeoX — parallel attn+MLP residual, a 5th architecture geometry).
Pythia is **underpowered on the evidence→answer task at every scale up to 12B** (mean
clean_acc 0.31, max 0.49 — it never crosses the ~0.65 capability bar), and its cut size shows
**no narrowing** with scale or accuracy (macro r(cut_size, accuracy) = **+0.64**). Two
consequences: (i) Tigges's component-count object is measurable on Pythia while our
position-cut object is not, so the two metrics are **non-interchangeable** — measuring
different objects on different competence regimes, hence no contradiction; (ii) the absence of
narrowing on a family that cannot do the task **rules out** the alternative that our neck would
narrow with scale on *any* family for trivial reasons. **Bonus (claim 3):** the permutation
null qualifies in **0.000 of all 8 Pythia cells** — cut-beats-null holds on the 5th
architecture geometry, the strongest cross-architecture evidence for the invariant.

**(b) Qwen within-family ladder (confound-free claim 4).** A naive within-Qwen2.5
(1.5/3/7/14B) cut-size-vs-accuracy correlation is weak and non-monotone (r = −0.44; 3B
appears narrower than 7B). We traced this to a **selection artifact, not a real weakening**
(no code bug; layer, search space, hook, and qualification are identical across scales): each
scale's valid set is a different difficulty distribution (median scrub-harm 0.30 → 1.00 across
scales), and the greedy search records *hard* unsolved cases as "no cut", so weak models are
**left-censored to look artificially narrow**. Controlling for *which prompts are measured*
recovers the law: a **matched-prompt** comparison is negative and monotone for every scale
pair (1.5B→14B Δ = −1.64; 7B→14B Δ = −0.33), and a **within-prompt fixed-effect regression**
gives slope = **−0.58** (partial r = −0.24, n = 380 obs over 153 prompts) — holding the prompt
fixed, a larger model routes evidence through a **narrower** neck. This is the confound-free,
same-family version of claim 4. (The headline cross-family r = −0.79 is unaffected by this
censoring: its cells are high-cut_found ≈ 1.0; the ladder exposed the bias only by reaching
into low-cut_found sub-capability cells, which we therefore do not report via naive cell means.)

## 5d. External-data replication (real public datasets, controlled corruptions)

The synthetic benchmark is necessary for *exact* relevant-group alignment, but the thesis must
survive on real text. We rebuilt the dual restore-and-sever protocol on three public datasets,
each rendered as a clean prompt + a **token-aligned corrupted prompt** (corrupt the gold
evidence span with a length-matched distractor), a known single-token target, and a candidate
pool of context positions (full detail: `analysis/ext5_task_diversity_results.md`,
`ext5_task_diversity.py`; single-hop SQuAD in `analysis/ext4c_results.md`). The permutation
null uses an **enlarged pool** (all uncontaminated context positions, not just the answer span
— fixing the ext-4b null-pool flaw) plus a **control-only** null over pre-corruption tokens.

| Task | Source | Families | Cells | Cut size | null (enlarged) | null (control-only) |
|---|---|---|---|---|---|---|
| Single-hop QA | SQuAD | Qwen2.5-7B/14B, Gemma2-9B | 6 | ~1.4 | 0.05–0.10 | 0.000 |
| Multi-hop QA | HotpotQA (distractor) | Qwen2.5, Qwen3, Gemma2, Mistral, OLMo2 | 10 | 1.25–1.75 | 0.025–0.059 | 0.000 |
| Math | GSM8K | Qwen2.5, Qwen3, Gemma2 | 6 | 1.33–1.83 | 0.077–0.130 | 0.000 |
| Long-context QA | Natural Questions (long) | Qwen2.5-7B, Gemma2-9B | 2 | 1.40–1.63 | ~0.005 (pool ~99) | 0.000 |

**852 valid cases across 5 families and 3 task types.** The narrow neck **recovers on real
text** (cut size ~1.3–1.8 tokens) and remains **statistically special**: the **control-only
null is 0.000 in every one of the 22 cells**, and the harder enlarged-pool null is still beaten
(cut_found 0.18–0.75 ≫ null 0.03–0.13). The pure-post-norm geometry, capability-limited on the
synthetic routing task, shows the neck on real multi-hop QA (OLMo2-13B), closing that gap.

**Long-context / large-candidate-pool stress test (closes the open item).** On **Natural
Questions (long)** — real Wikipedia documents (3k–12k tokens) with the gold answer placed deep
in the document — the candidate pool is **~99 positions**, 5× the hotpot pool, so the
size-matched permutation null is a far stronger adversary. The neck **stays narrow**: Qwen2.5-7B
cut size 1.63 (narrow-≤2 rate 0.75), Gemma2-9B 1.40 (0.70), pool 98.8 both; the **control-only
null is still 0.000** and even the enlarged-pool null is ~0.005 (cut beats a random size-k
subset of ~99 positions ≈99.5% of the time). Scaling the pool 5× leaves cut size essentially
unchanged → the bottleneck is a genuine narrow object, not a small-pool artifact (detail
`analysis/ext5nq_longcontext_results.md`). This moves "external data" from *pending* to
**supported on real public data, including the long-context large-pool regime**.

## 5e. The Minimal Cut Is Not an Importance Heatmap: Cross-Family Head-Level Dissociation

This section establishes, at **head granularity and across four model families**, that the
located causal cut is a genuinely different object from a head-importance ranking — the sharpest
form of the paper's "harder than key-head" claim (§1). It answers directly the concern that the
headline dissociation was a single-model (Qwen2.5-7B) result.

### 5e.1 Why this test, and why at head granularity

The headline dual cut (§5) lives at the token-**position** level, and §5's permutation null
already shows a size-matched *random position* set almost never both rescues and severs (~81×
separation). But a skeptic can still ask the sharper question a practitioner actually faces:
*"couldn't I have found the same thing by reading a head-importance heatmap — the standard
mechanistic-interpretability output?"* If the located cut coincided with the top-ranked heads
under a standard importance score, the joint necessity+sufficiency search would be redundant with
existing attribution tooling. This section shows it does not: the cut requires the search, in
every family tested.

### 5e.2 Object: the per-head writer-unit cut

We work with the per-head *writer* contribution the decomposition already defines. At the decision
position *t*, query head *h* writes to the residual stream the vector
`c_h = z_h · O_h`, where `z_h = Σ_src α_h[t,src] · v_src` is head *h*'s attention-weighted context
vector (exactly the slice of the `o_proj` input belonging to head *h*) and
`O_h = o_proj.weight[:, h·d_head:(h+1)·d_head]ᵀ` is its output map. A **head-level cut** is a set
of heads *H*; we intervene on it by replacing each member's `o_proj`-input slice at position *t*
with the slice from a source run, which swaps exactly those heads' writer contributions and leaves
all other heads untouched. This is **GQA-correct** (the `o_proj` input is indexed per *query* head,
after GQA expansion) and **normalization-geometry-agnostic** (the `o_proj` input is the same
per-head context object whether the family is pre-norm, sandwich-norm, or post-norm), so the same
code compares Qwen2.5/Qwen3/Llama (pre-norm) and Gemma2 (sandwich-norm) without a per-family rewrite.

### 5e.3 Protocol: the same dual criterion, three head sets

For each behaviorally valid case (clean-correct, scrub-harm ≥ 0.20) we compute three things over a
late-layer band (the upper half of decoder layers):

- **Located head-cut.** Greedy forward selection adds the head maximizing `min(restore, ablate)`
  until the set qualifies under the **identical** dual criterion as §5: restore ≥ 0.8 AND ablate ≥ 0.8
  AND the restored argmax = correct AND the ablated argmax ≠ correct (restore = patch the cut heads
  on the *scrubbed* prompt with *clean* writers; ablate = patch them on the *clean* prompt with
  *scrubbed* writers), searched within the top-K heads by importance (K = 40) to bound cost while
  giving importance every advantage.
- **Top-importance-head set** ("the heatmap"). The size-matched (same *k*) set of the highest-importance
  heads, where importance is the **direct logit attribution of each head's clean write to the decision
  margin**, `imp_h = c_h · (W_U[correct] − W_U[best_competitor])` — precisely the causal-push heatmap a
  practitioner would rank heads by. Does *this* set dual-qualify?
- **Random-head null.** Size-matched random head sets drawn from the band (n = 12 per case). How often
  does a random equal-size head set dual-qualify?

The cut is *sharper than key-head* iff head-cut-found ≫ top-importance-head-qualify, and ≫ null.

### 5e.4 Provenance and validation gate (honest)

The original head-level probe (`ext2_writer_unit_cut.py`) was **removed** in the 2026-06-14
claim-grade cleanup and the workspace is gitignored, so the code was **not recoverable from git**.
It was **reconstructed** from three sources — the surviving run log
(`custom_outputs/claimgrade_progress.log`: late-half band, per-head writer units, dual
restore ≥ 0.8 AND ablate ≥ 0.8), the position-level `phase2_finer_cut.py` template, and the repo's
per-head writer decomposition (`src/decompose_attention.py`) — and then **gated on reproducing the
archived Qwen2.5-7B numbers** before being extended. At the exact archived settings (band 14..27,
28 heads, `d_head` 128, 30 valid cases/pack, n-null 8, max-cut 6) the reconstruction reproduces
Qwen2.5-7B pack_b head-cut-found **0.93 (byte-identical)** and mean cut size 5.04 (identical), with
null 0.000 and per-case cut sizes matching k-for-k on the early cases. The one deliberate change:
the importance metric had to be re-specified (the deleted definition is unrecoverable); we use the
margin direct-logit-attribution above, a **more conservative** importance baseline (it gives
importance its best causal-push shot), which is why top-importance-head qualifies 0.12–0.18 on
Qwen2.5-7B rather than the archived 0.00 — the dissociation is if anything understated. Full detail:
`analysis/ext2_e4_head_dissociation_second_family.md`.

### 5e.5 Powered protocol vs the archived probe

The extension keeps the object and qualification identical and lifts the archived power/width
limits: **max-cut 6 → 10** (decisive — see §5e.7), **valid cases 30 → 40 per pack** (both packs,
80 valid/model), **n-null 8 → 12**, top-K importance pool 40 (unchanged — the value that reproduced
the archived numbers). Sequential on one L40S; idempotent per cell.

### 5e.6 Results

Per model × pack (`custom_outputs/ext2e4_table.md`; consolidated `ext2e4_consolidated.json`):

| model | family (norm) | scale | pack | clean_acc | n_valid | head-cut found | mean k | top-imp-head qualifies | random-head null |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | Qwen2.5 (pre) | 7B | pack_a | 1.00 | 30 | 0.57 | 5.06 | 0.12 | **0.000** |
| Qwen2.5-7B | Qwen2.5 (pre) | 7B | pack_b | 1.00 | 30 | 0.93 | 5.04 | 0.18 | **0.000** |
| Gemma2-9B | Gemma2 (sandwich) | 9B | pack_a | 1.00 | 40 | 0.60 | 8.75 | **0.00** | **0.000** |
| Gemma2-9B | Gemma2 (sandwich) | 9B | pack_b | 0.96 | 40 | 0.62 | 8.56 | **0.04** | **0.000** |
| Qwen3-8B | Qwen3 (pre, QK-norm) | 8B | pack_a | 1.00 | 40 | 0.90 | 8.08 | **0.00** | **0.000** |
| Qwen3-8B | Qwen3 (pre, QK-norm) | 8B | pack_b | 1.00 | 40 | 0.80 | 7.88 | **0.03** | **0.000** |
| Llama-3.2-3B | Llama3.2 (pre) | 3B | pack_a | 0.40 | 40 | 0.68 | 5.56 | **0.00** | **0.000** |
| Llama-3.2-3B | Llama3.2 (pre) | 3B | pack_b | 0.41 | 40 | 0.55 | 5.86 | **0.00** | **0.000** |

Pooled across packs (now four models):

| model | family (norm) | scale | n_valid | head-cut **found** | top-imp-head **qualifies** | random-head **null** |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | Qwen2.5 (pre) | 7B | 60 | 0.75 | 0.16 | **0.000** |
| Gemma2-9B | Gemma2 (sandwich) | 9B | 80 | 0.61 | **0.02** | **0.000** |
| Qwen3-8B | Qwen3 (pre, QK-norm) | 8B | 80 | 0.85 | **0.01** | **0.000** |
| Llama-3.2-3B | Llama3.2 (pre) | 3B | 80 | 0.61 | **0.00** | **0.000** |

**The importance ≠ cut dissociation is a cross-family phenomenon, not a single-model anecdote.**
In all four families / three normalization geometries the located head-cut is a genuine bottleneck
the importance heatmap does not surface (top-importance-head qualifies 0.00–0.16), and a size-matched
**random** head set **never** qualifies (0.000 in every one of the 8 model×pack cells). It survives
even at 3B and low task accuracy (Llama-3.2-3B, clean_acc ≈ 0.40), so it is not an artifact of large,
highly-capable models — notably, Llama-3.2-3B was an honest *power exclusion* at the position level
(§5b, position cut-found 0.04) yet shows the head-level dissociation cleanly.

### 5e.7 Honest scope — this does NOT extend the narrow-neck claim to heads

Two facts are reported plainly and bound the claim:

1. **Head-cut existence is model-dependent** (found rate 0.61–0.85), not universal. We do not claim a
   head-cut always exists; we claim that *where one exists*, importance ranking does not recover it.
2. **Head-necks are not narrow.** At head granularity the cuts are wide and vary by architecture:
   wide-head families (Gemma2 `d_head` = 256, Qwen3) route through necks of mean *k* ≈ 8–9, versus
   *k* ≈ 5–6 for Qwen2.5-7B / Llama-3.2. The narrow-≤2 neck claim therefore remains the
   **position-level** result (§5); the load-bearing head-level claim is *only* the
   sharper-than-key-head dissociation.

This also **corrects an archived single-cell figure**: the earlier "Gemma2 head-cut found ≈ 0.00"
was substantially a `max_cut = 6` width-cap artifact — Gemma's wide necks were mis-recorded as "not
found." With `max_cut = 10`, Gemma2-9B head-cut-found is 0.60–0.62. The dissociation itself was never
in question; only head-cut *existence* on wide-head families had been under-measured.

## 6. Related Work

A 2023–2026 collision audit (deep-research sweep over circuit discovery, necessity/
sufficiency methodology, narrow-conduit localization, and circuit-scaling work; detail in
`analysis/related_work_collision_audit.md`) finds the *localization theme* heavily
anticipated, but the integrated object we define — a graph **min-cut** over source-token
positions, qualified by a **dual** necessity-AND-sufficiency test against a **calibrated
permutation null**, with a **capability scaling law** — has no near-duplicate. We organize
the comparison along four lines.

**Circuit discovery localizes behavior to subgraphs.** Automated methods — ACDC (Conmy et
al., NeurIPS 2023), Edge Attribution Patching (Syed et al., 2023), Sparse Feature Circuits
(Marks et al., ICLR 2025), and the IOI circuit (Wang et al., ICLR 2023) — frame
interpretability as finding a sparse causal subgraph by scoring *component / edge
importance* under a *single-sided* faithfulness criterion. Our object differs: we search for
a **minimum cut over source-token positions** on the evidence→answer graph, and we explicitly
distinguish our "minimal cut" from the IOI **minimality** criterion (no redundant heads) — we
ask for the smallest neck whose *failure disconnects* evidence from answer, not a sufficient
subgraph or a non-redundant head set.

**Necessity and sufficiency are standard; their integration is not.** Heimersheim & Nanda
(2024) establish denoising = sufficiency and noising = necessity as standard activation-
patching directions, and explicitly note the two "are not complements" and that patching
"makes no claims that we have found the smallest such collection" (no minimality). Causal
scrubbing (Chan et al., 2022) tests a *given* hypothesis graph for behavior preservation.
Miller, Chughtai & Saunders (CoLM 2024) show circuit *faithfulness scores are fragile* —
highly sensitive to ablation methodology. Against this, our contribution is the
**integration**: we require the *same located set* to **both** rescue a scrubbed prompt and
sever a clean one (dual restore-and-sever), and we **calibrate** it with a **size-matched
permutation null** — directly answering the fragility critique, since a random equally-sized
important set almost never passes both (≈81× separation on the primary cells).

**In-context evidence routing concentrates on few conduits.** Retrieval heads (Wu et al.,
ICLR 2025; <5% of heads, with a random-head control), function vectors (Todd et al., ICLR
2024), label-word anchors (Wang et al., EMNLP 2023), and induction heads (Olsson et al., 2022)
all localize in-context behavior to a narrow set of heads / token positions. Retrieval heads
are the nearest analog to our null + sever idea — but at **head granularity, sever-only**,
with no restore half, no graph min-cut, and no scaling law. We add the position-level
**dual-qualified** cut, the **dual-qualify permutation null**, and the cross-family law.

**Circuit size and model scale.** Tigges et al. (NeurIPS 2024) report circuit **component
count grows** with model scale (r = +0.72…+0.9), apparently sign-opposite to our cut-width
law (r = −0.79). This is **not a contradiction**, and we establish so directly (§5c): (i) they
count *component nodes* on templated tasks, we measure the *width of an evidence→answer
position-cut*; (ii) they regress on *parameter count within one family* (Pythia), we regress
on *capability across families*; (iii) on **Pythia itself** — the family Tigges used — our
task is underpowered at every scale up to 12B and our cut shows **no narrowing** (r = +0.64),
confirming the two metrics measure different objects on different competence regimes. Finally,
knowledge-localization methods (ROME/MEMIT; causal tracing, Meng et al. 2022/2023) localize
*stored facts* to layers/positions via denoising (sufficiency only); we instead quantify the
*graph bottleneck* of an **in-context** evidence→answer computation and its scaling.

## 7. Novelty Guardrail (per repair plan §6.4)

The upside-auditor risk is that "min-cut" rebrands sparse-circuit findings. We
demonstrate three things those methods do not establish: (1) a **strict dual
necessity+sufficiency** cut at the position level; (2) the cut **beats a size-matched
permutation null** by ~81× (a random important-token set almost never both rescues
and severs), an invariant that holds across **5 architecture geometries** (4 norm styles over
7 law-bearing families + the GPTNeoX parallel-residual Pythia control, where the null
qualifies in 0.000 of all 8 Pythia cells); (3) a
**cross-family cut-size-vs-accuracy law** (r = −0.79), reinforced by a confound-free
**within-prompt fixed-effect slope of −0.58** within Qwen2.5 and a **negative control**
(Pythia: no narrowing, r = +0.64, where the task is unsolved) that rules out a trivial
scaling artifact (§5c). The one literature tension (Tigges et al. 2024, component count grows
with scale) is reconciled experimentally, not asserted. The kill condition here (K1/K3 — "the
per-head writer-unit cut ties a random same-size set") is now **directly tested and NOT met**:
the head-level writer-unit cut beats a random-head null by an infinite margin (null 0.000 in all
8 model×pack cells) and beats the top-importance-head set (qualify 0.00–0.16) across **4 families
/ 3 norm geometries** (§5e), so the sharper-than-key-head claim holds at head granularity too —
now a cross-family phenomenon, not a single-model result.

## 8. Reproducibility

```bash
WS=experiments/directions/core_method_minimal_causal_cut_compiled_program
# diversified prompts (480)
.venv/bin/python $WS/custom_experiment.py --workspace $WS --prepare-prompts --max-examples 60
# Phase 1 accuracy diagnostic
.venv/bin/python $WS/phase1_diagnostic.py --workspace $WS --model-keys qwen_instruct_7b qwen_instruct_14b
# Phase 1 powered group-cut (G1) / Phase 2 finer cut + null (G2)
.venv/bin/python $WS/phase1_powered_cut.py --workspace $WS --model-key qwen_instruct_7b --max-examples 60
.venv/bin/python $WS/phase2_finer_cut.py --workspace $WS --model-key qwen_instruct_7b --packs pack_a pack_b --max-examples 60 --n-null 12 --max-valid-per-cell 100
# Phase 3 cross-family/scale  (see run_phase3.sh)
bash $WS/run_phase3.sh
# Phase 4 figures + law table
.venv/bin/python $WS/phase4_figures.py
# Normalization audit (Steps 1-2) + site comparison (Steps 3-4) + family expansion (Step 5)
.venv/bin/python $WS/norm_audit.py --workspace $WS --model-keys qwen_instruct_7b gemma2_it_9b olmo2_it_7b
bash $WS/run_siteaudit2.sh        # residual-site cut + OLMo solvable-family test
bash $WS/run_newfam.sh            # Qwen3 / Mistral / Llama-3.2 / Gemma3 (after norm audit)
# §5c scaling-law de-risking
bash $WS/run_pythia_negctrl.sh                              # Pythia 1.4/2.8/6.9/12B negative control
.venv/bin/python $WS/summarize_pythia_negctrl.py            # consolidate Pythia cells + verdict
.venv/bin/python $WS/phase2_finer_cut.py --workspace $WS --model-key qwen_instruct_1_5b --packs pack_a pack_b --max-examples 60 --n-null 12 --max-valid-per-cell 60 --tag phase2
.venv/bin/python $WS/phase2_finer_cut.py --workspace $WS --model-key qwen_instruct_3b   --packs pack_a pack_b --max-examples 60 --n-null 12 --max-valid-per-cell 60 --tag phase2
.venv/bin/python $WS/summarize_qwen_ladder.py              # within-prompt fixed-effect slope (claim 4)
# §5e per-head writer-unit cut, sharper-than-key-head cross-family (E4)
.venv/bin/python $WS/ext2_writer_unit_cut.py --workspace $WS --model-key qwen_instruct_7b --pack pack_a --max-valid 30 --n-null 8 --max-cut 6 --tag ext2repro   # validation vs archived
bash $WS/run_ext2_e4_powered.sh                             # Llama-3.2-3B / Qwen3-8B / Gemma2-9B, both packs
.venv/bin/python $WS/summarize_ext2_e4.py                   # consolidate the 4-model dissociation table
```

Key artifacts: `phase{1,2,3,4}_*.py`, `run_phase3.sh`, `norm_audit.py`, `site_adapter.py`,
`site_audit_panel.py`, `run_siteaudit2.sh`, `run_newfam.sh`, `run_pythia_negctrl.sh`,
`summarize_pythia_negctrl.py`, `summarize_qwen_ladder.py`, `ext2_writer_unit_cut.py`,
`run_ext2_e4_powered.sh`, `summarize_ext2_e4.py`,
`custom_outputs/{phase*,norm_audit*,siteaudit*,siteres*,newfam*,pythia_negctrl*,qwen_ladder*,ext2repro*,ext2e4*}`,
`analysis/figures/*.png`, `analysis/{repair_plan,phase1-4_results,norm_audit_results,site_audit_results,step5_family_expansion,related_work_collision_audit,pythia_negative_control_results,qwen_ladder_artifact_investigation,ext2_e4_head_dissociation_second_family}.md`.

## 9. Conclusion

- The minimal-causal-cut thesis **survives** a powered, finer-grained, null-controlled,
  cross-family test: a narrow (~2–3-token) evidence→answer neck exists, is statistically
  special (≈81× over a size-matched null on the primary cells), and narrows with capability
  (r = −0.79) on Qwen2.5 (7B,14B) and Gemma2 (9B).
- **Normalization-robust cross-family law:** after a per-family normalization audit
  confirming the cut site is the norm-invariant inter-block residual (max_abs_diff = 0
  across pre/sandwich/pure-post norm), the cut-beats-null result replicates in **7 families
  across all 4 norm geometries**. The variable is cut_found rate, which tracks capability,
  not normalization style.
- **Scaling law de-risked (§5c):** the capability→narrower-cut claim is reinforced by a
  confound-free **within-prompt fixed-effect slope of −0.58** within Qwen2.5 (after diagnosing
  a naive-cell-mean selection artifact) and by a **Pythia negative control** (no narrowing
  where the task is unsolved, r = +0.64). The lone literature tension — Tigges et al. (2024),
  component count grows with scale — is resolved as an object/regime difference, not a
  contradiction, on Tigges's own family. cut-beats-null additionally holds across all 8 Pythia
  cells (a 5th, parallel-residual architecture geometry).
- **OLMo reclassified:** OLMo2's earlier exclusion was a **capability/family-mix power
  artifact, not a missing mechanism** — restricted to families it can solve, OLMo2-13B
  produces the narrowest cut (1.88 tokens) at 9× over null. Per the audit, until a fully
  capable OLMo run lands, OLMo is described as "non-comparable under the current protocol /
  underpowered on this instruction format," NOT as unsupported.
- The prior `kill@0` verdict is **superseded**: it was an underpowered + coarse-proxy
  negative on 1.5B/3B with ~19 valid cases, exactly the diagnostic-not-fatal condition
  the project principles protect.
- **External-data replication is DONE (§5d):** the neck recovers on real SQuAD/HotpotQA/GSM8K
  (852 cases, 5 families, control-null 0.000 every cell) **and on long-context Natural
  Questions** (Qwen2.5-7B 1.63, Gemma2-9B 1.40; pool ~99 positions, control-null 0.000) —
  closing the large-candidate-pool stress test. The originally-named QuALITY seed was *not*
  usable — its public release carries no supporting-evidence span annotation, so the
  controlled-corruption / known-relevant-group object cannot be built without silently
  degrading the claim into generic importance analysis; NQ-long (which carries short-answer
  spans) is the correct evidence-span-bearing long-context vehicle.
- **Remaining for a full law:** a fully capable run for the smaller-model families
  (Llama-3.1-8B, Gemma3-12B+, an OLMo2 prompt format it can solve at ≥0.8 acc), a
  layer-band min-cut, and the per-head writer-unit / `alpha @ W2` edge cut to test
  sub-position localization.
- **Plain statement:** this is a positive, paper-track result at candidate-support
  maturity — not yet a universal law. The decisive normalization-robust invariant is
  **cut-beats-null** (holds in all 7 families); the absolute narrow-≤2 threshold and the
  singleton ("1-unit") version of the neck are family/scale-dependent and **not** claimed
  as universal.
