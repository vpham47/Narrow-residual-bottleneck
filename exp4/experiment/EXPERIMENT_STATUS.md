# This project — Experiment Status (latest)

> Last updated: 2026-06-19. Single source of truth for current experiment state. For the
> consolidated results tables see `MAIN_RESULT.md` / `RESULTS_TABLES.md`; for the headline
> claim wording see `report.md`. This file tracks WHAT HAS BEEN RUN and its verdict.

## Overall status: **candidate_support** (paper-track), core complete + Related-Work de-risked

The minimal-causal-cut thesis holds: a narrow (~2–3 token) evidence→answer neck that is
jointly necessary+sufficient, beats a size-matched permutation null (~81× on primary cells),
narrows with capability, normalization-robust across 7 families × 4 norm geometries, echoed
on real text (single-hop / multi-hop QA + math + long-context NQ), and is the efficient
causal edit target.

## Experiment ledger

| Block | Coverage | Status | Verdict | Artifacts |
|---|---|---|---|---|
| Core min-cut + permutation null (Phases 1–4) | Qwen2.5-7B/14B, Gemma2-9B × 2 packs, 300+ cases | DONE | narrow null-beating neck; cut≈0.99 vs null 0.012 (~81×); r(acc,size)=−0.79 | `phase{1,2,3,4}_*`, `analysis/phase{1-4}_results.md` |
| Normalization audit + family expansion (Steps 1–5) | 7 families × 4 norm geometries | DONE | cut-beats-null in every capable cell; site norm-invariant (max_abs_diff=0) | `norm_audit.py`, `site_audit*`, `analysis/{norm_audit,site_audit,step5_family_expansion}_results.md` |
| Downstream utility (edit target) | Qwen2.5-7B/14B + Gemma2-9B × 2 packs, 214 cases | DONE | CLEAN WIN — min-cut break 1.00 vs random 0.20–0.53 (1.9–5.0×) | `ext3_*`, `analysis/ext3_downstream_utility_results.md` |
| External validity (real text) | SQuAD single-hop + HotpotQA multi-hop + GSM8K math, 5 real-task families, 22 cells | DONE | CLEAN WIN — narrow null-beating neck on real text; control-only null 0.000 every cell | `ext4c_*`, `ext5_*`, `analysis/{ext4c,ext5_task_diversity}_results.md` |
| **External: long-context large-pool** (NQ-long) | Natural Questions long, Qwen2.5-7B + Gemma2-9B, ~99-position pool | **DONE (2026-06-19)** | neck stays narrow (1.40–1.63) at 5× pool; control-null 0.000, enlarged-null ~0.005 → not a small-pool artifact | `ext5_task_diversity.py build_nq`, `analysis/ext5nq_longcontext_results.md`, `custom_outputs/ext5nq_*` |
| **Related-Work collision audit** | deep-research sweep (18 sources, 25 verified) | **DONE (2026-06-15)** | claims 2/3/4 novel; one real tension = Tigges et al. 2024 | `analysis/related_work_collision_audit.md`, `analysis/abstract_and_contributions_strategy.md` |
| **Pythia negative control** (claim-4 de-risk vs Tigges) | Pythia 1.4/2.8/6.9/12B × 2 packs, 8 cells | **DONE (2026-06-15)** | Pythia underpowered at ALL scales (max acc 0.49); cut does NOT narrow (r=+0.64); null=0.000 in all 8 cells | `run_pythia_negctrl.sh`, `summarize_pythia_negctrl.py`, `analysis/pythia_negative_control_results.md` |
| **Qwen within-family ladder** (claim 4) | Qwen2.5 1.5/3/7/14B × 2 packs | **DONE (2026-06-15)** | naive r=−0.44 was SELECTION ARTIFACT; confound-free within-prompt FE slope=−0.58 SUPPORTS claim 4 | `summarize_qwen_ladder.py`, `analysis/{qwen_within_family_ladder_results(SUPERSEDED),qwen_ladder_artifact_investigation}.md` |
| **E4: sharper-than-key-head, cross-family** (per-head writer-unit cut) | Qwen2.5-7B (validated) + Gemma2-9B + Qwen3-8B + Llama-3.2-3B; 4 fam / 3 norm geom; both packs; 60–80 valid/model | **DONE (2026-07-05)** | dissociation is a PHENOMENON not anecdote: top-imp-head qualifies 0.00–0.16, random-head null 0.000 in ALL 8 cells; head-cut found 0.61–0.85 (existence model-dependent, necks wide k≈5–9) | `ext2_writer_unit_cut.py` (reconstructed+validated), `run_ext2_e4_powered.sh`, `summarize_ext2_e4.py`, `analysis/ext2_e4_head_dissociation_second_family.md`, `custom_outputs/ext2e4_*` |

## Latest findings (2026-06-15) — Related-Work de-risking

### 1. Related-Work collision audit
- The localization THEME is crowded (IOI, retrieval heads, function vectors, ACDC/EAP/SFC) →
  claims 1/5/6 have neighbors to distinguish.
- The three flagged-novel claims SURVIVE collision: **claim 2** (dual restore-and-sever),
  **claim 3** (size-matched permutation null), **claim 4** (cut-width↓ with capability).
- One real, sign-opposite tension: **Tigges et al. NeurIPS 2024** (component count GROWS with
  scale, r=+0.72…0.9). Addressed by the two experiments below.

### 2. Pythia negative control (Tigges hardnull, leg 1+2)
- Pythia (the family Tigges used) is **underpowered on our task at every scale up to 12B**
  (mean clean_acc 0.31, max 0.49 — never crosses ~0.65 bar). → Tigges's component-count object
  and our position-cut object are **non-interchangeable** (different tasks/objects).
- Cut size shows **no narrowing** across 1.4B→12B (r(size,acc)=+0.64). → rules out "neck
  narrows with scale on any family for trivial reasons"; the −0.79 law is capability-bound.
- **Claim 3 strengthened:** permutation null = 0.000 in **all 8 cells** → cut-beats-null holds
  on a **5th architecture geometry** (GPTNeoX parallel attn+MLP residual).

### 3. Qwen within-family ladder + artifact investigation (claim 4, confound-free)
- Naive cross-scale cell means looked weak (r=−0.44, non-monotone 3B<7B).
- **Investigation: this is a SELECTION ARTIFACT, not a code bug.** Three stacked biases:
  (1) each scale's valid set is a different difficulty distribution (median scrub_harm
  0.30→0.75→1.00); (2) left-censoring — `greedy_min_cut` records HARD unsolved cases as "no
  cut", making weak models look artificially narrow; (3) the valid-per-cell cap compounds it.
- **Confound-free estimators recover claim 4:** matched-prompt Δ negative & monotone for every
  pair; within-prompt **fixed-effect slope = −0.58** (partial r −0.24, n_obs 380). Same prompt,
  bigger model → narrower cut.
- The headline cross-family **−0.79 is NOT contaminated** (its cells are high-cut_found ≈1.0,
  little censoring); the ladder only exposed the bias by reaching into low-cut_found weak cells.

## Code changes this round (in `custom_experiment.py`)
- `resolve_decoder_layers` extended for **GPTNeoX** (`gpt_neox.layers`, `attention` attr) — for
  the Pythia negative control. Other 7 families unaffected (resolver order preserves them).
- `MODEL_SPECS` += `pythia_{1_4b,2_8b,6_9b,12b}` (base, non-law-bearing negative-control family).

## No background jobs running. Disk: /dev/root ~80% (199G free); no model caches deleted.

## Open / next steps (none blocking the core claim)
- ✅ **DONE — report.md §6 + §5c:** experiment-backed Tigges reconciliation (within-prompt FE
  slope −0.58 + cross-family −0.79 + Pythia negative control) written into the report.
- ✅ **DONE — external-data line closed:** SQuAD/HotpotQA/GSM8K (§5d) + long-context NQ large-pool
  stress test (§5d, `ext5nq_longcontext_results.md`). QuALITY ruled out (no evidence spans).
1. **Optional, cleaner ladder figure:** report the matched-prompt / FE slope (unbiased), or
   restrict the ladder to capable cells (acc≥0.65). Do NOT publish the naive cell-mean r.
2. **Optional:** remove greedy censoring (open search budget so hard cases yield a large cut
   instead of `[]`) — only affects weak cells we exclude anyway.
3. Roadmap (pre-existing): layer-band min-cut; per-head writer-unit / `alpha @ W2` edge cut;
   a fully-capable run of the smaller-model families.
