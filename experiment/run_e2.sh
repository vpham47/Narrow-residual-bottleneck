#!/bin/bash
# This project -- E2: second confound-free scaling ladder. experiment_plan.md, Tier 1, E2.
#
# Family chosen: GEMMA2 (2B -> 9B -> 27B), not Llama-3.2. Why:
#   - Gemma2-2B and Gemma2-9B are ALREADY RUN (custom_outputs/gemladder_gemma2_it_{2b,9b}_*)
#     -- this script only has to add ONE new cell (27B), not build a ladder from scratch.
#   - All three checkpoints are already declared in custom_experiment.MODEL_SPECS.
#   - 2B (weak) -> 27B (strong) is a genuinely wide ~13.5x capability span, unlike the
#     Qwen3 8B->14B non-replication (both already strong).
# Trade-off: Gemma2-27B is ~54GB in bf16, too big for a single <=48GB GPU, so this cell
# runs with --load-in-8bit (bitsandbytes). Needs `pip install bitsandbytes` and separately
# accepting the license on https://huggingface.co/google/gemma-2-27b-it if you haven't.
#
# IMPORTANT, read before trusting the result: the 2B-vs-9B slope currently on file is
# POSITIVE (cut gets WIDER, not narrower -- see analysis/gemma_fe.md), the opposite sign
# from the Qwen2.5 headline. That could be noise from few matched prompts (n=12) at the
# weak end, or a genuine problem. Adding the 27B "genuinely strong" endpoint is what
# actually answers "is it a real law or a Qwen quirk" -- this run's result is NOT a
# foregone conclusion either way.
#
# Usage: bash run_e2.sh
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
OUT=custom_outputs
mkdir -p "$OUT" e1_logs
PROG=e1_logs/e2_progress.log
echo "=== E2 second-ladder (Gemma2-27B completion) run START $(date -u +%FT%TZ) ===" | tee -a "$PROG"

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
    echo "=== E2 run ABORTED $(date -u +%FT%TZ) ===" | tee -a "$PROG"
    exit "$rc"
  fi
  echo "[ok  ] $summ" | tee -a "$PROG"
}

# same settings (max-examples, n-null, max-valid-per-cell, tag) as the already-completed
# 2B/9B cells, so all three pool cleanly into one ladder.
run "$OUT/gemladder_gemma2_it_27b_summary.json" \
  "$PY" phase2_finer_cut.py --workspace . --model-key gemma2_it_27b --packs pack_a pack_b \
    --max-examples 240 --n-null 12 --max-valid-per-cell 60 --load-in-8bit --tag gemladder

echo "=== 27B cell done -- running within-prompt FE across the full 2B/9B/27B ladder ===" | tee -a "$PROG"
"$PY" gemma_fe.py 2>&1 | tee -a "$PROG"

echo "=== E2 DONE $(date -u +%FT%TZ) ===" | tee -a "$PROG"
touch "$OUT/E2_RUN_DONE"
echo ""
echo "Full results: analysis/gemma_fe.md (+ analysis/gemma_fe.json)"
