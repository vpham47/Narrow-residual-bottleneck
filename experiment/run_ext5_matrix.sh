#!/bin/bash
# This project — task-diversity claim-grade matrix (detached, idempotent).
# tasks: hotpot (multi-hop QA), gsm8k (math). models: Qwen2.5-7B, Gemma2-9B, Qwen3-8B.
# 2 shards each. Each cell writes its own summary JSON; existing cells are skipped.
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
OUT=custom_outputs
PROG=$OUT/ext5_matrix_progress.log
echo "=== ext5 matrix START $(date -u +%FT%TZ) ===" >> "$PROG"

run () {
  local summ="$1"; shift
  if [ -f "$summ" ]; then echo "[skip] $summ" >> "$PROG"; return 0; fi
  echo "[run ] $(date -u +%T) :: $*" >> "$PROG"
  "$@" >> "$PROG" 2>&1
  [ $? -ne 0 ] && echo "[FAIL] $*" >> "$PROG" || echo "[ok  ] $summ" >> "$PROG"
}

for task in hotpot gsm8k; do
  for mk in qwen_instruct_7b gemma2_it_9b qwen3_8b; do
    run "$OUT/ext5_${task}_${mk}_summary.json" \
      $PY ext5_task_diversity.py --workspace . --task $task --model-key $mk \
        --shards 0 1 --n-items 700 --max-valid 60 --n-null 12 --n-control 16 --max-cut 4 --tag ext5
  done
done
echo "=== ext5 matrix DONE $(date -u +%FT%TZ) ===" >> "$PROG"
touch "$OUT/EXT5_MATRIX_DONE"
