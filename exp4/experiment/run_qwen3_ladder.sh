#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
V="${PYTHON:-python3}"
LOG=hardnull_logs/qwen3_ladder.log; : > "$LOG"
echo "=== qwen3 ladder start $(date) ===" >> "$LOG"
for mk in qwen3_8b qwen3_14b; do
  echo ">>> $mk $(date +%H:%M:%S)" >> "$LOG"
  stdbuf -oL -eL "$V" phase2_finer_cut.py --workspace . --model-key "$mk" --packs pack_a pack_b \
    --max-examples 60 --n-null 12 --max-valid-per-cell 60 --layer-label half --tag q3ladder >> "$LOG" 2>&1
done
echo "=== qwen3 ladder done $(date) ===" >> "$LOG"
