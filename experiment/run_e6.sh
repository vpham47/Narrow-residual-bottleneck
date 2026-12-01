#!/bin/bash
# This project -- E6: base vs. instruct model check. experiment_plan.md, Tier 2, E6.
#
# Closes: "everything is instruct-tuned -- is the bottleneck a fine-tuning artifact?"
# Runs the SAME cut-search pipeline (phase2_finer_cut.py, unmodified) on Qwen2.5-7B-BASE
# (the released non-chat checkpoint) and compares against the ALREADY-EXISTING
# Qwen2.5-7B-Instruct results (custom_outputs/phase2_qwen_instruct_7b_pack_*_cases.csv,
# n_valid=100/pack) -- so this only costs ONE new model run, not two.
#
# Same architecture/depth as the instruct checkpoint (base->instruct is a fine-tune, not a
# different model), so --layer-label half is correct here without a layerband re-check
# (unlike the Llama base/instruct-GENERATION mismatch that broke E2's ladder).
#
# ~40-60 valid cases per the plan's protocol (--max-valid-per-cell 60 x 2 packs).
#
# Usage: bash run_e6.sh
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
OUT=custom_outputs
mkdir -p "$OUT" e1_logs
PROG=e1_logs/e6_progress.log
echo "=== E6 base-vs-instruct run START $(date -u +%FT%TZ) ===" | tee -a "$PROG"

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
    echo "=== E6 run ABORTED $(date -u +%FT%TZ) ===" | tee -a "$PROG"
    exit "$rc"
  fi
  echo "[ok  ] $summ" | tee -a "$PROG"
}

run "$OUT/e6_qwen_base_7b_summary.json" \
  "$PY" phase2_finer_cut.py --workspace . --model-key qwen_base_7b --packs pack_a pack_b \
    --max-examples 240 --n-null 12 --max-valid-per-cell 60 --tag e6

echo "=== base cell done -- building base-vs-instruct comparison ===" | tee -a "$PROG"
"$PY" summarize_e6.py 2>&1 | tee -a "$PROG"

echo "=== E6 DONE $(date -u +%FT%TZ) ===" | tee -a "$PROG"
touch "$OUT/E6_RUN_DONE"
echo ""
echo "Full results: analysis/e6_base_vs_instruct_results.md (+ custom_outputs/e6_consolidated.json)"
