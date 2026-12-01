#!/bin/bash
# This project -- E2 (third ladder): Llama 3.x span (1B -> 3B -> 8B), no quantization.
#
# Built because the Gemma2-27B point (run_e2.sh) needed int8 quantization to fit a single
# <=48GB GPU, and its result looks like a quantization artifact rather than a capability
# signal. Every checkpoint here fits bf16 natively (1B ~2-3GB, 3B ~6-7GB, 8B ~16-17GB), so
# this ladder has no quantization confound at all -- a clean second opinion.
#
# LAYER CORRECTION (2026-07-06): the first full run of this ladder used the default
# --layer-label half and got a backwards cut_found pattern (1B 0.58-0.98 -> 3B 0.04-0.10 ->
# 8B 0.00-0.017), which broke the within-prompt FE (0 matched prompts). A layerband_cut.py
# diagnostic on all three scales found the dual-qualifying cut lives in the FIRST QUARTER
# of the network for 3B and 8B (cut_found ~0 from "half" onward, ~0.7-0.9 at quarter-depth);
# 1B is shallow enough that "half" happened to still work reasonably. "half" is simply the
# wrong depth for this family/generation -- NOT a universal site across every family, which
# is itself consistent with (and sharpens) the paper's existing layer-band claim. Fixed by
# adding a "quarter" layer label to custom_experiment.resolve_layer_index (matches
# layerband_cut.py's f=0.25 sweep point exactly for 16/28/32-layer models) and using it for
# ALL THREE scales below, so the whole ladder uses one consistent, family-appropriate depth.
#
# If you already ran the OLD (half-layer) version, its outputs are still on disk under the
# same custom_outputs/llamaladder_*_summary.json names this script writes to -- move them
# aside first (they're the invalidated run) or this script's skip-if-done logic will skip
# every cell and do nothing:
#   mkdir -p custom_outputs/llamaladder_half_INVALID && \
#   mv custom_outputs/llamaladder_*_shard*.csv custom_outputs/llamaladder_*_summary.json \
#      custom_outputs/llamaladder_half_INVALID/ 2>/dev/null
#
# Needs: separate HF license acceptance for meta-llama/Llama-3.2-1B-Instruct and
# meta-llama/Llama-3.1-8B-Instruct (different repos than the 3B you already use), even if
# you've already accepted Llama-3.2-3B's license.
#
# Usage: bash run_e2_llama.sh
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
OUT=custom_outputs
mkdir -p "$OUT" e1_logs
PROG=e1_logs/e2_llama_progress.log
echo "=== E2 Llama ladder run START $(date -u +%FT%TZ) ===" | tee -a "$PROG"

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
    echo "=== E2 Llama ladder run ABORTED $(date -u +%FT%TZ) ===" | tee -a "$PROG"
    exit "$rc"
  fi
  echo "[ok  ] $summ" | tee -a "$PROG"
}

# same settings (max-examples, n-null, max-valid-per-cell) as the Gemma/Qwen ladders, for
# a like-for-like comparison. No --load-in-8bit anywhere in this script. --layer-label
# quarter per the layerband diagnostic above (NOT the default half).
for mk in llama32_it_1b llama32_it_3b llama31_it_8b; do
  run "$OUT/llamaladder_${mk}_summary.json" \
    "$PY" phase2_finer_cut.py --workspace . --model-key "$mk" --packs pack_a pack_b \
      --max-examples 240 --n-null 12 --max-valid-per-cell 60 --layer-label quarter --tag llamaladder
done

echo "=== all 3 Llama cells done -- running within-prompt FE across the ladder ===" | tee -a "$PROG"
"$PY" llama_fe.py 2>&1 | tee -a "$PROG"

echo "=== E2 Llama ladder DONE $(date -u +%FT%TZ) ===" | tee -a "$PROG"
touch "$OUT/E2_LLAMA_RUN_DONE"
echo ""
echo "Full results: analysis/llama_fe.md (+ analysis/llama_fe.json)"
