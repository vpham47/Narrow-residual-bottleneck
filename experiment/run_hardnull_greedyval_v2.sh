#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
V="${PYTHON:-python3}"
LOG=hardnull_logs/full.log
echo "=== hardnull run start $(date) n_null=40 cap=25 ===" >> $LOG
for spec in "qwen_instruct_7b pack_a pack_b" "qwen_instruct_14b pack_a" "gemma2_it_9b pack_a"; do
  set -- $spec; mk=$1; shift
  echo ">>> $mk $@ $(date +%H:%M:%S)" >> $LOG
  stdbuf -oL -eL $V hardnull_greedyval.py --workspace . --model-key $mk --packs "$@" \
    --max-examples 60 --n-null 40 --max-valid-per-cell 25 --tag hardnull >> $LOG 2>&1
done
echo "=== hardnull run done $(date) ===" >> $LOG
