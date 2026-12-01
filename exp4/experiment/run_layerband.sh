#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
V="${PYTHON:-python3}"
LOG=hardnull_logs/lb_full.log
: > "$LOG"
echo "=== layerband start $(date) 10valid 5layers nnull12 ===" >> "$LOG"
for spec in "qwen_instruct_7b pack_a" "qwen_instruct_7b pack_b" "gemma2_it_9b pack_a"; do
  set -- $spec; mk=$1; shift
  echo ">>> $mk $* $(date +%H:%M:%S)" >> "$LOG"
  stdbuf -oL -eL "$V" layerband_cut.py --workspace . --model-key "$mk" --packs "$@" \
    --max-examples 45 --n-null 12 --max-valid-per-cell 10 \
    --layer-fracs 0.25 0.4 0.55 0.7 0.85 --tag layerband >> "$LOG" 2>&1
done
echo "=== layerband done $(date) ===" >> "$LOG"
