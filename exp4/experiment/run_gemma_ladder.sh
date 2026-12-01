#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
V="${PYTHON:-python3}"
LOG=hardnull_logs/gemma_ladder.log; : > "$LOG"
echo "=== gemma2 ladder start $(date) ===" >> "$LOG"
# 2b and 9b: enough valid cases for a within-prompt FE; use phase2 (produces per-case cut sizes)
for mk in gemma2_it_2b gemma2_it_9b; do
  echo ">>> $mk $(date +%H:%M:%S)" >> "$LOG"
  stdbuf -oL -eL "$V" phase2_finer_cut.py --workspace . --model-key "$mk" --packs pack_a pack_b \
    --max-examples 60 --n-null 12 --max-valid-per-cell 60 --layer-label half --tag gemladder >> "$LOG" 2>&1
done
echo "=== gemma2 ladder done $(date) ===" >> "$LOG"
