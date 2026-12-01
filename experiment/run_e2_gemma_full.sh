#!/bin/bash
# This project -- E2: Gemma2 ladder (2B -> 9B -> 27B), FULL RE-RUN at a family-consistent layer.
#
# The original run used --layer-label half (the framework default) for all three scales.
# 9B was already validated at half elsewhere in this repo, but 27B's result at half
# (cut_found_rate=0.0 on pack_a; mean_cut_size=4.77, among the widest of any cell in the
# whole paper, on pack_b) was originally blamed on int8 quantization -- except 27B had
# never actually been layer-diagnosed, and the exact same "collapses at half, huge size
# where it doesn't collapse" signature turned out to be a wrong-layer artifact (NOT
# quantization) in both the Llama3.x and OLMo2 ladders once checked.
#
# Rather than fixing only 27B and leaving 2B/9B at a different layer (the exact mistake
# already caught and fixed once for the Llama ladder), this re-runs ALL THREE Gemma2
# scales at --layer-label quarter, so the whole ladder is internally consistent.
#
# IMPORTANT HONESTY NOTE: this is a PATTERN-BASED choice, not a Gemma2-specific diagnostic
# confirmation. Quarter has never been worse than half, and was decisively better wherever
# half failed, in every family checked so far (Llama-1B/3B/8B, OLMo2-7B/13B) -- but Gemma2-9B
# uniquely already worked fine at half (unlike Llama-3B/8B), so it's possible quarter is
# neutral-to-slightly-worse for Gemma2 specifically. If so, it will show up directly in 9B's
# own cut_found_rate/null_rate below -- inspect it before trusting the ladder's slope blindly.
#
# 27B still needs --load-in-8bit (54GB in bf16 doesn't fit a single <=48GB GPU) -- that
# confound is NOT resolved by this script, only the layer-choice confound is.
#
# This OVERWRITES the previous half-layer results for all three scales (moves them aside
# first, doesn't delete them) so gemma_fe.py picks up the corrected data cleanly.
#
# Usage: bash run_e2_gemma_full.sh
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
OUT=custom_outputs
mkdir -p "$OUT" e1_logs

# archive the old half-layer results (all 3 scales) so the skip-if-done logic below
# doesn't just no-op on cells that already exist under the same filenames.
if [ -f "$OUT/gemladder_gemma2_it_2b_summary.json" ] || [ -f "$OUT/gemladder_gemma2_it_9b_summary.json" ] \
   || [ -f "$OUT/gemladder_gemma2_it_27b_summary.json" ]; then
  ARCHIVE="$OUT/gemladder_half_INVALID_$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir -p "$ARCHIVE"
  mv "$OUT"/gemladder_gemma2_it_*_pack_*_cases.csv "$ARCHIVE"/ 2>/dev/null
  mv "$OUT"/gemladder_gemma2_it_*_summary.json "$ARCHIVE"/ 2>/dev/null
  echo "[archive] moved previous half-layer Gemma2 results to $ARCHIVE"
fi

PROG=e1_logs/e2_gemma_full_progress.log
echo "=== E2 Gemma2 FULL ladder re-run (layer=quarter) START $(date -u +%FT%TZ) ===" | tee -a "$PROG"

run () {
  local summ="$1"; shift
  if [ -f "$summ" ]; then
    echo "[skip] $summ already exists" | tee -a "$PROG"
    return 0
  fi
  echo "[run ] $(date -u +%T) :: $*" | tee -a "$PROG"
  "$@" 2>&1 | tee -a "$PROG"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then
    echo "[FAIL] rc=$rc :: $*" | tee -a "$PROG"
    echo "=== E2 Gemma2 full run ABORTED $(date -u +%FT%TZ) ===" | tee -a "$PROG"
    exit "$rc"
  fi
  echo "[ok  ] $summ" | tee -a "$PROG"
}

run "$OUT/gemladder_gemma2_it_2b_summary.json" \
  "$PY" phase2_finer_cut.py --workspace . --model-key gemma2_it_2b --packs pack_a pack_b \
    --max-examples 240 --n-null 12 --max-valid-per-cell 100 --layer-label quarter --tag gemladder

run "$OUT/gemladder_gemma2_it_9b_summary.json" \
  "$PY" phase2_finer_cut.py --workspace . --model-key gemma2_it_9b --packs pack_a pack_b \
    --max-examples 240 --n-null 12 --max-valid-per-cell 100 --layer-label quarter --tag gemladder

run "$OUT/gemladder_gemma2_it_27b_summary.json" \
  "$PY" phase2_finer_cut.py --workspace . --model-key gemma2_it_27b --packs pack_a pack_b \
    --max-examples 240 --n-null 12 --max-valid-per-cell 100 --layer-label quarter \
    --load-in-8bit --tag gemladder

echo "=== all 3 Gemma2 cells done -- running within-prompt FE across the full ladder ===" | tee -a "$PROG"
"$PY" gemma_fe.py 2>&1 | tee -a "$PROG"

echo "=== E2 Gemma2 full ladder DONE $(date -u +%FT%TZ) ===" | tee -a "$PROG"
touch "$OUT/E2_GEMMA_FULL_RUN_DONE"
echo ""
echo "Full results: analysis/gemma_fe.md (+ analysis/gemma_fe.json)"
echo ""
echo "Check gemma2_it_9b's cut_found_rate/null_rel above against the OLD half-layer numbers"
echo "(archived under custom_outputs/gemladder_half_INVALID_*/gemladder_gemma2_it_9b_summary.json:"
echo "  pack_a cut_found=0.933 mean_size=2.625 null_rel=0.0015; pack_b cut_found=0.45 mean_size=3.222 null_rel=0.0)"
echo "before trusting the ladder -- quarter should be similar-or-better, not worse."
