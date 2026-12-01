#!/bin/bash
set -e
PY=${PYTHON:-python3}
# 1) OLMo2-13B accuracy check first (cheap) — decide if it can bear the law
$PY phase1_diagnostic.py --workspace . --model-keys olmo2_it_13b --max-examples 12 --out custom_outputs/phase3_olmo13_diag.csv
# 2) Qwen2.5-14B Phase 2 (2nd Qwen scale), both packs
$PY phase2_finer_cut.py --workspace . --model-key qwen_instruct_14b --packs pack_a pack_b --max-examples 60 --n-null 10 --max-valid-per-cell 60 --tag phase3
# 3) Gemma2-9B Phase 2 (2nd family), pack_a (pack_b underpowered)
$PY phase2_finer_cut.py --workspace . --model-key gemma2_it_9b --packs pack_a --max-examples 60 --n-null 10 --max-valid-per-cell 60 --tag phase3
echo "ALL_PHASE3_DONE"
