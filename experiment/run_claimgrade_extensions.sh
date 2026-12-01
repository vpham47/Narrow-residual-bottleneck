#!/bin/bash
# This project — claim-grade expansion of all four extensions.
# Detached-safe: each cell writes its own summary JSON; cells whose summary already
# exists are SKIPPED (idempotent resume). A crash/disconnect loses at most one cell.
# Progress is appended to custom_outputs/claimgrade_progress.log.
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
OUT=custom_outputs
PROG=$OUT/claimgrade_progress.log
mkdir -p "$OUT"
echo "=== claim-grade extensions START $(date -u +%FT%TZ) ===" >> "$PROG"

run () {  # run <summary_json> <cmd...>
  local summ="$1"; shift
  if [ -f "$summ" ]; then
    echo "[skip] $summ exists" >> "$PROG"; return 0
  fi
  echo "[run ] $(date -u +%T) :: $*" >> "$PROG"
  "$@" >> "$PROG" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then echo "[FAIL rc=$rc] $*" >> "$PROG"; else echo "[ok  ] $summ" >> "$PROG"; fi
}

# Capability-adequate families/scales. Gemma2-9B is a 2nd family; Qwen2.5-7B/14B = 2 scales.

############ EXT-3 downstream utility: 2 scales + 2nd family x 2 packs ############
for mk in qwen_instruct_7b qwen_instruct_14b gemma2_it_9b; do
  for pk in pack_a pack_b; do
    run "$OUT/ext3_${mk}_${pk}_summary.json" \
      $PY ext3_downstream_utility.py --workspace . --model-key $mk --pack $pk \
        --families mode_pick route_pick tool_mode_pick \
        --max-examples 60 --max-valid 40 --tag ext3
  done
done

############ EXT-4b external free-form QA: 2 scales + 2nd family x 2 shards ############
for mk in qwen_instruct_7b qwen_instruct_14b gemma2_it_9b; do
  run "$OUT/ext4b_${mk}_summary.json" \
    $PY ext4b_freeform_qa.py --workspace . --model-key $mk --shards 0 1 \
      --n-items 500 --max-valid 80 --n-null 10 --max-cut 4 --tag ext4b
done

echo "=== claim-grade extensions DONE $(date -u +%FT%TZ) ===" >> "$PROG"
touch "$OUT/CLAIMGRADE_ALL_DONE"
