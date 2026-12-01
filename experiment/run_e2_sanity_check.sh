#!/bin/bash
# This project -- E2 quantization sanity check (run this BEFORE trusting the 27B ladder point).
#
# Gemma2-27B's int8 (--load-in-8bit) result looks like a quantization artifact:
# cut_found_rate=0.0 on pack_a (despite clean_accuracy=0.76 -- a genuinely capable model
# that never once produces a qualifying cut is not a pattern any other cell shows) and
# mean_cut_size=4.77 on pack_b (far above every other cell in the whole paper, including
# weaker models). This reruns a SMALL subsample of pack_a (the more suspicious cell) in
# native bf16 -- no --load-in-8bit -- letting `device_map="auto"` auto-offload whatever
# doesn't fit in your GPU's VRAM to CPU RAM instead of quantizing.
#
# This will be SLOW per-example (CPU<->GPU transfers on every forward pass), so it only
# scores a small subsample (--max-valid-per-cell 12) instead of the full 60. Before
# running, check free system RAM -- you need roughly 60-80GB free to hold the
# CPU-offloaded portion of the model (27B in bf16 is ~54GB total):
#   free -h
# If you don't have that much free RAM, this will fail or thrash -- stop and tell me
# rather than letting it hang.
#
# Usage: bash run_e2_sanity_check.sh
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
OUT=custom_outputs
mkdir -p "$OUT" e1_logs
PROG=e1_logs/e2_sanity_progress.log
echo "=== E2 Gemma2-27B bf16 (no quantization) sanity check START $(date -u +%FT%TZ) ===" | tee -a "$PROG"

if [ -f "$OUT/gemladder_sanity_gemma2_it_27b_summary.json" ]; then
  echo "[skip] already done: $OUT/gemladder_sanity_gemma2_it_27b_summary.json" | tee -a "$PROG"
else
  "$PY" phase2_finer_cut.py --workspace . --model-key gemma2_it_27b --packs pack_a \
    --max-examples 60 --n-null 12 --max-valid-per-cell 12 --tag gemladder_sanity \
    2>&1 | tee -a "$PROG"
fi

echo "=== sanity check DONE $(date -u +%FT%TZ) ===" | tee -a "$PROG"
echo ""
echo "Compare custom_outputs/gemladder_sanity_gemma2_it_27b_summary.json (bf16, n<=12, pack_a)"
echo "against custom_outputs/gemladder_gemma2_it_27b_summary.json's pack_a entry (int8, n=60, cut_found=0.0)."
echo ""
echo "If the bf16 subsample finds a non-zero cut_found_rate / a mean_size closer to 9B's ~2.6,"
echo "that confirms int8 quantization was degrading the patch, and the 27B ladder point should be"
echo "re-run in bf16 (CPU-offloaded, slow, but clean) rather than trusted as currently recorded."
echo "If it STILL shows cut_found=0.0 in bf16 too, that's a much more interesting genuine finding"
echo "(a truly capable model with no narrow joint-qualifying cut) -- tell me either way and we'll"
echo "figure out what it means."
