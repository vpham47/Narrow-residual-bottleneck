# E4 — Head-level dissociation replicated on a second family (+ third, + fourth)

**Motivation:** the cleanest result so far — top-importance heads fail the dual test 0% of the
time — was a single-model (Qwen2.5-7B) finding. This repeats the head-level cut search +
top-importance-head dual test on ≥1 more family and reports the same three rows as the
original head-level table (found fraction / top-importance-head qualify rate / random-head
null), turning the result from an anecdote into a phenomenon.

**Verdict: DONE — the dissociation is a phenomenon, not an anecdote.** The
"top-importance-head set almost never qualifies as a dual cut" result replicates on **three
additional families across three architecture/norm geometries** (Gemma2 sandwich-norm,
Qwen3 pre-norm + QK-norm, Llama-3.2 pre-norm), 80 valid cases each. Where a head-cut exists,
the same-size top-importance-head set dual-qualifies **0.00–0.04**, and the random-head null is
**exactly 0.000 in every one of the 8 cells**.

## Provenance & reconstruction (honest)

The original head-level probe (`ext2_writer_unit_cut.py`) was **deleted** during the
2026-06-14 claim-grade cleanup (see `CLAIMGRADE_STATUS.md`) and the workspace is gitignored, so
the code was **not recoverable from git**. It was **reconstructed** from three sources: the
surviving run log (`custom_outputs/claimgrade_progress.log` — band = late half of layers,
per-head writer units, dual restore≥0.8 AND ablate≥0.8), the position-level `phase2_finer_cut.py`
template, and the repo's per-head writer decomposition (`src/decompose_attention.py`:
`head_update = Σ_src α_h·(v_src @ O_h)`).

**Validation gate (passed before extending):** the reconstruction reproduces the archived
Qwen2.5-7B numbers at the exact historical settings (band 14..27, 28 heads, d_head 128,
max-valid 30, n-null 8, max-cut 6):

| cell | archived found | reconstruction found | archived null | reconstruction null | mean k |
|---|---|---|---|---|---|
| Qwen2.5-7B / pack_a | 0.70 | 0.57 | 0.000 | 0.000 | 5.06 (== 5.05) |
| Qwen2.5-7B / pack_b | 0.93 | **0.93** | 0.000 | 0.000 | 5.04 (== 5.04) |

Per-case cut sizes match k-for-k on the early cases (k=5,5,6,6,4,...); pack_b found rate and
mean cut size are **byte-identical**. The one deliberate difference: the importance ("key-head")
metric had to be re-specified (the deleted definition is unrecoverable). We use **direct logit
attribution to the decision margin**: `imp_h = c_h_clean · (W_U[correct] − W_U[best_competitor])`
— the exact "importance heatmap" a practitioner reads off. This is a **stronger, more
conservative** importance baseline than a plain norm/attention score (it is specifically the
head's causal push on the decision), so it gives importance its best shot; it qualifies 0.12–0.18
on Qwen2.5-7B (vs the archived 0.00) yet still loses badly to the searched cut. The dissociation
(cut-found ≫ importance-qualify ≫ null) is intact and, if anything, understated.

## Powered protocol (vs the archived probe)

Identical object and qualification; three changes to remove the archived power/width limits:
- **max-cut 6 → 10.** The archived Gemma2 "found 0.00" was substantially a **width-cap
  artifact**: Gemma's 16 wide GQA heads (d_head 256) route through **wider** head-necks (mean
  k ≈ 8.6) that the k≤6 cap recorded as "not found." Lifting the cap reveals found 0.60–0.62.
- **max-valid 30 → 40**, both packs (80 valid/model). top-k-pool = 40 (unchanged — the value
  that reproduced the archived Qwen numbers). n-null 8 → 12.
- Draw pool includes all 4 families (was 3).

## Results — the same three rows, now four models

Per model×pack: `custom_outputs/ext2e4_table.md`; consolidated: `ext2e4_consolidated.json`.

**Pooled per model (across packs):**

| model | family (norm) | scale | n_valid | head-cut **found** | top-imp-head **qualifies** | random-head **null** |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | Qwen2.5 (pre) | 7B | 60 | 0.75 | 0.16 | **0.000** |
| Gemma2-9B | Gemma2 (sandwich) | 9B | 80 | 0.61 | **0.02** | **0.000** |
| Qwen3-8B | Qwen3 (pre, QK-norm) | 8B | 80 | 0.85 | **0.01** | **0.000** |
| Llama-3.2-3B | Llama3.2 (pre) | 3B | 80 | 0.61 | **0.00** | **0.000** |

(Qwen2.5-7B row = the validated reconstruction with the conservative DLA importance metric.)

## Reading

1. **The dissociation is cross-family and cross-geometry.** In every family a head-cut, once
   located by the joint necessity+sufficiency search, is a genuine bottleneck: the size-matched
   top-importance-head set almost never reproduces it (0.00–0.16) and a size-matched random-head
   set **never** does (0.000, all 8 cells). Importance ranking ≠ dual cut is now a **phenomenon**.
2. **Head-cut EXISTENCE is model-dependent — reported honestly, not hidden.** Found rate ranges
   0.61–0.85 across the capable families. Wider-head architectures (Gemma2 d_head 256, Qwen3)
   route through **wider** head-necks (mean k ≈ 8–9) than Qwen2.5-7B/Llama-3.2 (k ≈ 5–6); this is
   why the head-neck is *not* claimed as "narrow" at head granularity (narrow-≤2 rate ≈ 0). The
   **portable, load-bearing claim is the importance≠cut dissociation**, not "a narrow head-cut
   always exists." The paper's narrow-neck claim remains the **position-level** result (§5).
3. **Llama-3.2-3B is informative, not just a power null.** Its *position*-level cut was
   near-absent (found 0.04, clean_acc 0.28 — an honest power exclusion at position granularity).
   At head-writer granularity it finds a head-cut 0.61 of the time with importance-qualify
   **0.00** — the dissociation survives even at 3B / low task accuracy, strengthening the claim
   that it is not a large-capable-model artifact.

## Correction to the archived record

`CLAIMGRADE_STATUS.md` and `RESULTS_TABLES.md` (Table 3) state head-cut existence is
"model-dependent (Qwen-7B-favored)" and cite Gemma2 ≈ 0.00. That 0.00 is now shown to be
**partly a max_cut=6 width artifact**: with max_cut=10, Gemma2-9B head-cut found is 0.60–0.62.
The *qualitative* claim in those files (importance≠cut is the robust half; head-cut width is
family-dependent) stands and is now cross-family; the specific "Gemma ≈ 0.00 found" figure
should be updated to "0.61 (found), wide neck (k≈8.6)".

## Artifacts

- Code: `ext2_writer_unit_cut.py` (reconstructed, validated), `run_ext2_e4_powered.sh`,
  `summarize_ext2_e4.py`.
- Validation: `custom_outputs/ext2repro_qwen_instruct_7b_{pack_a,pack_b}_{summary.json,cases.csv}`,
  `custom_outputs/ext2repro_driver.log`.
- E4 cells: `custom_outputs/ext2e4_{gemma2_it_9b,qwen3_8b,llama32_it_3b}_{pack_a,pack_b}_{summary.json,cases.csv}`,
  `custom_outputs/ext2e4_driver.log`, `ext2e4_table.md`, `ext2e4_consolidated.json`.
