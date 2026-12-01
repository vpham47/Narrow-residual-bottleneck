# This project — Repair / Reset Plan

> Minimal Causal Cut of the Compiled Program —— 真正连接"证据"与"答案"的最小瓶颈是什么？
>
> Status before this plan: `kill@0` termination memo, verdict `partial-but-still-failure`.
> Triage verdict (2026-06-09): **Tier 1, salvageable** (adj 61, value ceiling 82) — NOT a clean
> falsification; the negative is a power leak + weak cut-object proxy, not a Direction-50-style
> construction-true zero. This plan is the execution spec to convert the existing partial-positive
> signal into a paper-grade narrow+stable causal-cut result.

---

## 0. Headline claim we are trying to establish (unchanged from original idea)

Successful evidence→answer computation in LLMs passes through a **very small, stable causal cut**
(graph bottleneck) on the compiled-program graph — often 1–2 units/edges — rather than a broad
diffuse path; and this minimal cut is a **sharper, more atomic interpretability object** than
"key head" or "key token", with a **cut-size-vs-accuracy law** and direct downstream utility
(targeted editing, robust patching, failure localization, principled compression).

Support is declared **only** if narrow cuts (≤2 units) are found at high rate **and** are
**stable** across paraphrase packs (Jaccard well above a permutation null) on **≥2 law-bearing
families × ≥2 scales** with **≥150 valid analyzable cases per cell / ≥300 total**.

---

## 1. Why the prior cycle "failed" — root-cause diagnosis

The 5-iteration cycle (Qwen2.5 1.5B/3B, 4 families, 2 packs, 96 prompts) was labeled
`partial-but-still-failure`, but the failure is manufactured by four fixable defects. The required
signal is genuinely **present**:

- jointly sufficient-and-necessary late cuts found in **57.9%** of valid cases;
- `narrow_cut_rate = 0.368`, `singleton_cut_rate = 0.158`, `mean_min_cut_size = 2.18`;
- real single-group necks both rescue and sever (3B `route_pick`→`["beta_track"]`,
  `mode_pick`→`["observation"]`, `claim_verify`→`["switch_code"]`);
- scale trend is in the predicted direction (3B has more singleton/narrow cuts than 1.5B).

| # | Defect (where) | Evidence | Consequence |
|---|---|---|---|
| **D1 — Power leak** | toy data, low clean accuracy | `clean_accuracy = 0.417`, `valid_case_rate = 0.198` → only **~19 analyzable cases**; stability computed over **3 matched cases** | Metrics estimated off a near-empty denominator; `exact_cut_match_rate = 0.000` is uninformative, not a falsification |
| **D2 — Weak cut object** | `custom_experiment.py` token-**group** residual patch at one "half" layer (`GROUP_ORDER` L24; `patched_probs` L682; powerset over 3–4 `relevant_groups` L778) | The patched object is a coarse 3–4-group residual swap, **not** the writer-unit / path-patched graph the idea names; report §12 concedes "late-layer prompt-group states rather than full recovered writer-unit graphs" | The tested "cut" is not the idea's object; min-cut over 3–4 groups is granularity-starved (best possible singleton rate is structurally capped) |
| **D3 — Fake stability estimate** | cross-pack exact-match over **3** comparable cases | `exact_cut_match_rate = 0.000`, `mean_cut_jaccard = 0.639` from a 3-case denominator; no permutation null | Cannot distinguish "unstable cut" from "no statistical power"; no calibrated baseline for what "stable" even means |
| **D4 — Single family** | Qwen2.5 only | `model_family_coverage_count = 1` | No cross-family law; cannot meet claim-readiness bar |

**Skeptic's sharpest warning (must be neutralized, not ignored):** all 3 singleton cuts and 5/7
narrow cuts come from the **single cell 3B/pack_a (11 valid cases)**; the matched 3B/pack_b cell
yields **zero** singletons. So "scale points the predicted way" currently rests on one favorable
cell. **This plan's power-up + permutation-null + cross-pack-balanced design exists specifically
to test whether that cell generalizes or was noise.** If, after the power-up, narrow+stable cuts
remain confined to single favorable cells, that becomes a genuine kill signal (see §7).

---

## 2. Strategy overview — four phases, gated

Each phase has an explicit **go/no-go gate**; we do not spend the next phase's compute unless the
gate passes. Phases 1–2 are the de-risking core (single-GPU cheap); Phase 3 is the cross-family
scale-up (the expensive arm); Phase 4 is the paper centerpiece.

```
Phase 1  Fix the power leak (data + accuracy)        → gate G1: valid_case_rate ≥ 0.6, ≥150 valid cases/cell
Phase 2  Sharpen the cut object (writer-graph) + null → gate G2: narrow_cut_rate ≥ 0.5 AND beats permutation null
Phase 3  Cross-family / cross-scale scale-up          → gate G3: narrow+stable on ≥2 families × ≥2 scales
Phase 4  Centerpiece law + causal confirmation        → deliverables: Sankey, cut-size-vs-accuracy law, necessity control
```

---

## 3. Phase 1 — Fix the power leak (D1)

**Objective:** make the model actually solve the task so the valid-case denominator is large and
cut metrics are estimated off ≥150 cases per cell, not ~19.

**Actions**

1. **Raise clean accuracy to ≥0.8** on every (family, scale, pack) cell before any cut search:
   - simplify label sets and reduce the answer space where the current 6-way
     `FINAL_LABEL=<red|blue|green|black|white|gold>` is unnecessarily hard;
   - add 2–3 few-shot demos per family (the harness already renders demos —
     `render_demo_text`, `demo_rows_for_family` L403/L460) and tune demo count to lift accuracy;
   - if accuracy still < 0.8 at 1.5B, treat 1.5B as below-task and rely on ≥3B for that family
     (do **not** let an unsolved cell starve the denominator).
2. **Add an explicit accuracy precheck stage** in `custom_experiment.py`: compute clean argmax
   accuracy per cell first; **only** prompts the model solves cleanly (and where the scrub does
   measurable harm, current `harm_threshold=0.20`, L760) enter the cut search. Log
   `clean_accuracy`, `valid_case_rate`, and `n_valid` per cell.
3. **Scale prompt inventory** so each (family, scale, pack) cell yields **≥150 valid cases** after
   the precheck (currently 96 prompts total → expand to ~600–800 prompts; reuse the existing
   generator `generate_prompt_rows` L524 with more `--max-examples`).
4. Keep the 4 families (`mode_pick`, `route_pick`, `tool_mode_pick`, `claim_verify`) and both
   lexical packs; **balance** valid cases across packs so the pack_a/pack_b stability comparison is
   no longer a 3-case estimate.

**Gate G1 (must pass to proceed):** `clean_accuracy ≥ 0.8` and `valid_case_rate ≥ 0.6` and
`n_valid ≥ 150` on at least the 3B cells of both packs. If G1 fails, the problem is the benchmark,
not the model — fix data before touching the cut object.

---

## 4. Phase 2 — Sharpen the cut object + calibrated null (D2, D3)

This is the scientific core: move from a coarse token-group residual swap to the **writer-unit /
path-patched graph** the idea actually specifies, and define "narrow/stable" against a calibrated
null instead of an arbitrary threshold.

**Actions**

1. **Build the compiled-program graph on the idea's native units.** Reuse the repo's existing
   writer decomposition (`src/decompose_attention.py`: per-head `alpha`, `writer = V·O`,
   `writer_proj_target`, `signed_contribution` at the answer position) to define graph **nodes** as
   `(layer, head, source-token-unit)` writer contributions rather than whole token groups. Edges
   are scored by **path-patching** strength (donor clean → receiver scrubbed) into the answer-label
   logit direction.
   - Keep the existing token-group residual cut as a **baseline** ("coarse cut") so we can show the
     finer object is sharper, not just different.
2. **Multi-layer joint cuts.** Replace the single locked `selected_layer=half` with a **layer band**
   (e.g. the late third of layers); a candidate cut may span layers. The min-cut search runs over
   the writer-unit graph, not the 3–4 group powerset.
3. **Genuine min-cut, not brute powerset.** With finer units the powerset is intractable; use a
   greedy/beam min-cut search over edges (or a max-flow/min-cut approximation on the path-patch-
   weighted graph) to find the smallest subset that is **jointly sufficient (restore ≥0.8) and
   necessary (ablate ≥0.8)** — preserve the existing dual `joint_score = min(restore, ablate)`
   criterion (L803) as the qualification rule; only the search space and node granularity change.
4. **Permutation / random-cut null (fixes D3 + skeptic).** For every found min-cut of size *k*,
   draw N size-matched **random** cuts (same *k*, same layer band, random units) and recompute
   restore/ablate. Report:
   - `narrow_cut_rate` of true cuts **minus** null;
   - severing the true min-cut must disconnect evidence→answer **while a size-matched random cut
     does not** (this is also the Phase-4 necessity control);
   - "narrow" is a claim **relative to the null**, not relative to the arbitrary `≤2` constant.
5. **Real stability test.** Compute cut Jaccard across ≥50 matched paraphrase/pack pairs per cell
   (not 3); report the **full Jaccard distribution** and compare against a permutation null for
   stability. `exact_cut_match_rate` stays as a secondary, strict metric.

**Gate G2 (must pass to fund Phase 3):** on the Phase-1-powered 3B cells, writer-graph
`narrow_cut_rate ≥ 0.5` **and** true-cut narrowness/stability **statistically beats the random-cut
null** (not just beats an arbitrary threshold). If finer units do **not** beat the coarse-group
baseline or the null, the "sharper than key-head/key-token" claim is in real jeopardy — escalate to
the §7 kill check.

---

## 5. Phase 3 — Cross-family / cross-scale scale-up (D4)

**Objective:** turn a single-family signal into a cross-family law.

**Actions**

1. Run the Phase-2 pipeline on **≥2 law-bearing families beyond Qwen2.5**:
   - Qwen2.5 (1.5B/3B/**7B**), **Gemma 2 (9B/27B)**, **OLMo 2 (7B/13B)**.
   - (Per memory: prefer **Gemma 2**, not Gemma 3.) Pythia is **negative-control only** — do not
     use it to bear or kill the law.
2. Report `cut_found_rate`, `narrow_cut_rate`, `singleton_cut_rate`, `mean_min_cut_size`, and the
   stability-vs-null result **per family and per scale**.
3. Test the predicted scale trend explicitly: does narrow-cut rate **strengthen with scale**
   (the existing 1.5B→3B trend predicts it will)? Fit the trend across the 0.5B–27B span.
4. Target **≥300 valid datapoints per family** for claim readiness.

**Gate G3 (claim-readiness):** narrow + stable (above-null) cuts replicate on **≥2 families × ≥2
scales** with ≥150 valid cases/cell. Only then promote to candidate claim.

---

## 6. Phase 4 — Centerpiece law + causal confirmation (paper deliverables)

Produce the figures the original idea names (§d) and the decisive causal control:

1. **Causal Sankey of the min-cut** — evidence tokens (left) → highlighted minimal writer-unit neck
   (middle) → answer (right), per representative family.
2. **Cut-size-vs-accuracy law** — correct samples route through **narrower / more-stable** necks
   than error samples; plot cut size and stability against per-sample correctness across scales.
3. **Necessity control (decisive):** severing the identified min-cut disconnects evidence→answer
   while severing a **size-matched random cut does not** (already instrumented in Phase 2.4).
4. **Novelty / related-work guardrail (gating, not optional):** the upside auditor warns the
   min-cut may read as a rebranding of path patching / ACDC / sparse feature circuits. The write-up
   must demonstrate something those methods do **not** establish:
   - the **strict dual necessity+sufficiency** criterion at the cut level (not just attribution);
   - a **cross-family cut-size-vs-accuracy law** (a quantitative law, not a case study);
   - **cross-pack stability above a permutation null** (the part that makes it an *object*, not a
     per-prompt artifact).
   If the result reduces to "effective computation routes through small subgraphs" with no new law,
   it is incremental — say so honestly rather than overclaim.

---

## 7. Honest kill conditions (when to write a real no-go memo)

This direction is protected as high-value, so early weak results do **not** kill it. But the
following are genuine falsifications and warrant a high-confidence no-go memo:

- **K1:** After Phase 1 power-up (≥150 valid cases/cell), writer-graph narrow cuts **do not beat
  the random-cut null** — i.e. "narrowness" is a measurement artifact, not a real bottleneck.
- **K2:** Narrow+singleton cuts remain confined to **isolated favorable cells** (the current
  3B/pack_a situation) and **fail to replicate** across packs/families once power is adequate —
  cross-pack Jaccard stays at null level on ≥2 families.
- **K3:** The finer writer-unit cut is **not sharper** than the coarse token-group baseline and adds
  no law beyond known sparse-circuit findings (novelty guardrail §6.4 fails).

A kill on K1/K2/K3 is a real result (the bottleneck is diffuse / unstable / not novel) — record it
as failure per the project's no-praise-for-negatives rule; do **not** relabel a one-sided importance
result as a "narrower surviving claim."

---

## 8. Instrumentation change list (`custom_experiment.py`)

Concrete edits, in dependency order:

1. **Accuracy precheck + per-cell denominators** (Phase 1.2): add a stage that filters to
   clean-solved + scrub-harmful cases before cut search; log `clean_accuracy`, `valid_case_rate`,
   `n_valid` per (family, scale, pack).
2. **Prompt inventory scale-up** (Phase 1.3): expand `generate_prompt_rows` output to ~600–800
   prompts; simplify label set / add few-shot demos to lift accuracy.
3. **Writer-graph cut object** (Phase 2.1–2.3): new module that pulls per-head writer
   contributions from the `decompose_attention` path, builds the `(layer, head, source-unit)` graph
   with path-patch edge scores, and runs greedy/min-cut search over a **layer band**. Preserve the
   existing dual `restore_score≥0.8 ∧ ablate_score≥0.8` qualification (`evaluate_case_for_layer`
   L754 / `joint_score` L803). Keep the token-group cut as a baseline path.
4. **Permutation null + necessity control** (Phase 2.4): size-matched random-cut sampler; report
   true-minus-null narrowness and the random-cut necessity control.
5. **Real stability test** (Phase 2.5): Jaccard over ≥50 matched pairs/cell; emit full distribution
   + null comparison, not a single `exact_cut_match_rate` scalar off 3 cases.
6. **Per-family/scale reporting** (Phase 3): extend the summary/report builders to break every cut
   metric out by family and scale.
7. **Figures** (Phase 4): Sankey + cut-size-vs-accuracy plot generators into `custom_outputs/`.

---

## 9. Required workspace doc updates (per direction contract)

- Each iteration: `analysis/iteration_{NN}_idea_anchor.md` (pre-run) and
  `analysis/iteration_{NN}_new_reader_explanation.md` (post-run), all mandatory fields.
- Update `external_data_sources.md`: the current internal-synthetic justification stands for
  Phases 1–2, but the **external follow-up** (structured retrieval QA with explicit evidence fields
  + matched clean/corrupted variants — current seed `google-research-datasets/quality`) should be
  scheduled as the Phase-3/4 external-validity round; document why synthetic-first is correct
  (exact group alignment needed for restore/ablate) and the external build plan.
- `report.md` must keep `Original-Idea Support Audit` + `Related Work` (with the §6.4 novelty
  distinctions vs path-patching / ACDC / sparse feature circuits made explicit).
- `termination_decision.md`: the existing `kill@0` memo must be **revised** — it overstates "not
  underpowered" given `valid_case_rate = 0.198` and a 3-case stability denominator; the revised
  memo should state the prior cycle was an underpowered + weak-proxy negative, superseded by this
  plan.

---

## 10. Execution commands

```bash
# environment
conda activate attention-as-mlp   # or: source .venv/bin/activate

WS=experiments/directions/core_method_minimal_causal_cut_compiled_program

# (Phase 1) regenerate the powered-up prompt set
.venv/bin/python $WS/custom_experiment.py --workspace $WS --prepare-prompts --max-examples <N>

# summarize
.venv/bin/python $WS/custom_experiment.py --workspace $WS --summarize-workspace
```

After every substantive run, update `dev_progress/progress_log.md`, `current_state.md`,
`next_steps.md`, and `artifacts_index.md` with artifact paths and the cell-level metrics.

---

## 11. One-paragraph summary

The prior This project cycle is a **power-starved, coarse-proxy negative**, not a falsification: the
dual sufficient-and-necessary narrow cut already appears in 57.9% of valid cases, but on only ~19
analyzable cases, a single-layer 3–4-token-group residual swap, a 3-case stability estimate, and one
family. This plan (1) fixes the power leak (clean accuracy ≥0.8, ≥150 valid cases/cell), (2) replaces
the group proxy with the writer-unit / path-patched min-cut the idea actually names and tests
narrowness/stability against a **permutation null**, (3) scales to ≥2 law-bearing families × ≥2
scales, and (4) delivers the Sankey + cut-size-vs-accuracy law + random-cut necessity control. Gates
G1–G3 decide whether to keep spending; K1–K3 define an honest kill if narrow cuts fail to beat the
null or to replicate beyond favorable cells.
