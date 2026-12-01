#!/usr/bin/env bash
# Figure 2, Panel C -- corruption cross-transfer.
#
# Runs the score-level transfer test:
#   locate cut under length-matched / random-token / near-miss corruption,
#   then score that same cut against each held-out corruption pair.
#
# Usage from experiment/:
#   bash run_panelC_xfer.sh
#
# Or submit on SLURM:
#   sbatch --gres=gpu:1 --mem=64G --time=08:00:00 --wrap="bash run_panelC_xfer.sh"

set -uo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
OUT="custom_outputs"
LOGDIR="e1_logs"
LOG="$LOGDIR/panelC_xfer_progress.log"

mkdir -p "$OUT" "$LOGDIR"
echo "=== Panel C cross-transfer START $(date -u +%FT%TZ) ===" | tee -a "$LOG"

run_cell () {
  local model_key="$1"
  local summary="$OUT/panelC_xfer_${model_key}_summary.json"

  if [ -f "$summary" ]; then
    echo "[skip] $summary already exists" | tee -a "$LOG"
    return 0
  fi

  echo "[run ] $(date -u +%T) :: $model_key" | tee -a "$LOG"
  stdbuf -oL -eL "$PY" panelC_cross_transfer.py \
    --workspace . \
    --model-key "$model_key" \
    --shards 0 1 \
    --n-items 400 \
    --max-valid 40 \
    --layer-label half \
    --max-cut 6 \
    --tag panelC_xfer \
    2>&1 | tee -a "$LOG"

  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then
    echo "[FAIL] rc=$rc :: $model_key" | tee -a "$LOG"
    echo "=== Panel C cross-transfer ABORTED $(date -u +%FT%TZ) ===" | tee -a "$LOG"
    exit "$rc"
  fi
  echo "[ok  ] $summary" | tee -a "$LOG"
}

run_cell qwen_instruct_7b
run_cell gemma2_it_9b

echo "=== Panel C cross-transfer DONE $(date -u +%FT%TZ) ===" | tee -a "$LOG"
echo "Outputs:"
echo "  $OUT/panelC_xfer_qwen_instruct_7b_cases.csv"
echo "  $OUT/panelC_xfer_qwen_instruct_7b_summary.json"
echo "  $OUT/panelC_xfer_gemma2_it_9b_cases.csv"
echo "  $OUT/panelC_xfer_gemma2_it_9b_summary.json"
