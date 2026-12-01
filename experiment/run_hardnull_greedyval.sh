#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
V="${PYTHON:-python3}"
LOG=hardnull_logs/full.log; mkdir -p hardnull_logs
echo "=== hardnull full run start $(date) ===" | tee -a $LOG
# Qwen2.5-7B both packs (primary), 14B pack_a, Gemma2-9B pack_a. 30 valid/cell, n_null=100.
$V hardnull_greedyval.py --workspace . --model-key qwen_instruct_7b --packs pack_a pack_b --max-examples 60 --n-null 100 --max-valid-per-cell 30 --tag hardnull 2>&1 | tee -a $LOG
$V hardnull_greedyval.py --workspace . --model-key qwen_instruct_14b --packs pack_a --max-examples 60 --n-null 100 --max-valid-per-cell 30 --tag hardnull 2>&1 | tee -a $LOG
$V hardnull_greedyval.py --workspace . --model-key gemma2_it_9b --packs pack_a --max-examples 60 --n-null 100 --max-valid-per-cell 30 --tag hardnull 2>&1 | tee -a $LOG
echo "=== hardnull full run done $(date) ===" | tee -a $LOG
