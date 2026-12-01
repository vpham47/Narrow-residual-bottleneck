# This project — Phase 4 Results (Centerpiece Law + Figures)

_Built 2026-06-14 from the Phase 2-3 per-case CSVs (`phase4_figures.py`, no GPU)._

_Status note (2026-06-19): this is the historical Phase-4 law note. Later workspace
extensions closed the external-data line (SQuAD/HotpotQA/GSM8K + long-context NQ) and
expanded family/norm coverage; see `../EXPERIMENT_STATUS.md`, `../RESULTS_TABLES.md`,
and `../report.md` for the current writing status._

## Consolidated cross-family/scale law table

| cell | family | scale | clean_acc | n_valid | cut_found | narrow (≤2) | mean_cut_size | true-cut qualify | null (relevant) | null (all-evid) |
|---|---|---|---|---|---|---|---|---|---|---|
| Gemma2-9B/pack_a | Gemma2 | 9 | 0.648 | 60 | 0.933 | 0.65 | 2.63 | 0.933 | 0.000 | 0.000 |
| Qwen2.5-7B/pack_a | Qwen2.5 | 7 | 0.789 | 100 | 1.000 | 0.90 | 2.56 | 1.000 | 0.018 | 0.000 |
| Qwen2.5-7B/pack_b | Qwen2.5 | 7 | 0.876 | 100 | 1.000 | 0.86 | 2.40 | 1.000 | 0.018 | 0.002 |
| Qwen2.5-14B/pack_a | Qwen2.5 | 14 | 0.933 | 60 | 1.000 | 1.00 | 2.00 | 1.000 | 0.000 | 0.000 |
| Qwen2.5-14B/pack_b | Qwen2.5 | 14 | 0.920 | 60 | 1.000 | 0.95 | 2.38 | 1.000 | 0.025 | 0.005 |

## Two headline quantitative results

1. **Cut-size-vs-accuracy law: Pearson r = −0.786** (across 5 cells, 2 families,
   3 scales). More capable models (higher clean accuracy) route evidence→answer
   through a **narrower** minimal causal neck. The original idea's exact
   prediction ("大模型靠更稳/更窄的 cut 获胜") and centerpiece figure.
   → `analysis/figures/cut_size_vs_accuracy.png`

2. **True-cut vs permutation null: 0.987 vs 0.012 ≈ 81× specialness.** The greedily
   located min-cut qualifies as a dual sufficient-and-necessary cut ~99% of the
   time; a **size-matched random** cut of the same evidence tokens qualifies only
   ~1.2% (relevant pool) / ~0.1% (all-evidence pool). The located neck is a genuine
   bottleneck, not an artifact of patching a couple of tokens.
   → `analysis/figures/true_cut_vs_null.png`

3. **Min-cut Sankey schematic** for representative Qwen2.5-14B/pack_a cases per
   family (evidence groups → ~2-token neck → answer).
   → `analysis/figures/min_cut_sankey.png`

## What this establishes for the original idea

The original idea (方向 98): *successful evidence→answer computation passes through
a very small causal cut (graph bottleneck), and that minimal cut is a sharper
interpretability object than "key head" / "key token"; bigger models win by a
narrower/more stable cut.* Phase 1-4 support:

- **Small bottleneck exists and is narrow:** mean cut size ~2.0-2.6 tokens out of a
  10-group prompt; narrow-cut (≤2) rate 0.65-1.00 across all cells.
- **It is a real bottleneck (sharper than importance):** the strict dual
  necessity+sufficiency cut beats a calibrated permutation null by ~81× — a
  size-matched random important-token set almost never both rescues and severs.
- **Bigger models → narrower neck:** Pearson r = −0.79, with Qwen-14B reaching a
  clean 2.0-token neck (narrow rate 1.00).
- **Cross-family:** holds on Qwen2.5 and Gemma2 (Gemma narrower-rate lower but
  still null-beating).

## Honest scope statement (carry into report)

- The neck is **~2-3 tokens, not a single token**: singleton-cut rate ≤ 0.02. The
  defensible claim is "a narrow 2-3-unit neck," not "a 1-unit neck."
- The cut object here is a **position-level residual cut** searched greedily over
  relevant-group token positions (finer than the prior cycle's token-group cut).
  The per-head writer-unit / `alpha @ W2` edge cut is the next refinement and would
  test sub-token-position localization; it is not required for the present law.
- Superseded by later workspace extensions: the external-data line is now complete
  for the current paper-track claim (SQuAD/HotpotQA/GSM8K + long-context NQ), and the
  normalization/family audit extends the cut-beats-null invariant to 7 families × 4
  norm geometries. Remaining full-law hardening is fully-capable runs for previously
  underpowered families plus layer-band / writer-unit refinements.
- The cut-size-vs-accuracy law is currently a **cell-level** trend (capability →
  cut size). A per-sample correct-vs-error contrast is limited because cuts are only
  searched on clean-correct (valid) cases by construction; a future round can add an
  error-case cut search (where the model is wrong) to sharpen that axis.
