#!/bin/bash
# This project -- E5: corruption-method robustness ablation. experiment_plan.md, Tier 2, E5.
#
# Closes: "your causal setup depends on one specific corruption method (length-matched
# span-swap) -- does the cut move if you corrupt differently?" Builds 3 parallel
# corruptions of the SAME SQuAD item (same passage/question/gold) and compares cut
# location (Jaccard overlap) + size stability across them:
#   1. length-matched semantic distractor (the paper's existing default)
#   2. random-token corruption (noise, not a real word)
#   3. adjacent/near-miss distractor (a real word from the SAME passage, as close as
#      possible to the gold span -- the hardest, most confusable corruption)
#
# 1 dataset (SQuAD) x 2 models (Qwen2.5-7B, Gemma2-9B) x 2 shards, ~30 valid/shard
# (target ~40-60/cell per the plan). Low cost: reuses e1/ext4c's exact primitives, no
# new model downloads beyond what E1 already pulled.
#
# Usage: bash run_e5.sh
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
OUT=custom_outputs
mkdir -p "$OUT" e1_logs
PROG=e1_logs/e5_progress.log
echo "=== E5 corruption-robustness run START $(date -u +%FT%TZ) ===" | tee -a "$PROG"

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
    echo "=== E5 run ABORTED $(date -u +%FT%TZ) ===" | tee -a "$PROG"
    exit "$rc"
  fi
  echo "[ok  ] $summ" | tee -a "$PROG"
}

for mk in qwen_instruct_7b gemma2_it_9b; do
  run "$OUT/e5_${mk}_summary.json" \
    "$PY" e5_corruption_robustness.py --workspace . --model-key "$mk" \
      --shards 0 1 --n-items 400 --max-valid 30 --n-null 15 --n-control 16 \
      --max-cut 6 --tag e5
done

echo "=== all E5 cells done $(date -u +%FT%TZ) -- building consolidated table ===" | tee -a "$PROG"
"$PY" summarize_e5.py 2>&1 | tee -a "$PROG"

echo "=== E5 corruption-robustness run DONE $(date -u +%FT%TZ) ===" | tee -a "$PROG"
touch "$OUT/E5_RUN_DONE"
echo ""
echo "Full results: analysis/e5_corruption_robustness_results.md"
echo "Raw per-cell: custom_outputs/e5_consolidated.json"
