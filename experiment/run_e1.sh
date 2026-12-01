#!/bin/bash
# This project — E1: port the deep robustness checks (threshold sweep, importance-matched
# hard null, greedy-optimality) onto real data. experiment_plan.md, Tier 1, E1.
#
# Runs 4 cells consecutively (2 datasets x 2 model families spanning normalization schemes),
# each as 2 shards (lexical-pack-equivalent) so n_valid >= 60/cell:
#   squad  x qwen_instruct_7b   (SQuAD, single-hop, pre-norm)
#   squad  x gemma2_it_9b       (SQuAD, single-hop, sandwich-norm)
#   hotpot x qwen_instruct_7b   (HotpotQA, multi-hop, pre-norm)
#   hotpot x gemma2_it_9b       (HotpotQA, multi-hop, sandwich-norm)
# then runs summarize_e1.py to print + write the consolidated results table.
#
# Usage: bash run_e1.sh
# Resumable: a cell already producing its summary JSON is skipped on rerun.
# Override interpreter with PYTHON=/path/to/python bash run_e1.sh
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
OUT=custom_outputs
mkdir -p "$OUT" e1_logs
PROG=e1_logs/progress.log
echo "=== E1 real-data robustness run START $(date -u +%FT%TZ) ===" | tee -a "$PROG"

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
    echo "=== E1 run ABORTED $(date -u +%FT%TZ) ===" | tee -a "$PROG"
    exit "$rc"
  fi
  echo "[ok  ] $summ" | tee -a "$PROG"
}

for task in squad hotpot; do
  for mk in qwen_instruct_7b gemma2_it_9b; do
    run "$OUT/e1_${task}_${mk}_summary.json" \
      "$PY" e1_real_data_robustness.py --workspace . --task "$task" --model-key "$mk" \
        --shards 0 1 --n-items 600 --max-valid 40 --n-null 30 --n-control 16 \
        --max-cut 6 --max-combos 600 --tag e1
  done
done

echo "=== all E1 cells done $(date -u +%FT%TZ) — building consolidated table ===" | tee -a "$PROG"
"$PY" summarize_e1.py 2>&1 | tee -a "$PROG"

echo "=== E1 real-data robustness run DONE $(date -u +%FT%TZ) ===" | tee -a "$PROG"
touch "$OUT/E1_RUN_DONE"
echo ""
echo "Full results: analysis/e1_real_data_robustness_results.md"
echo "Raw per-cell: custom_outputs/e1_consolidated.json"
