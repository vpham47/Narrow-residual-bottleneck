#!/bin/bash
set -e
PY=${PYTHON:-python3}
for mk in qwen3_8b mistral_it_7b llama32_it_3b gemma3_it_4b; do
  echo "##### $mk #####"
  $PY phase2_finer_cut.py --workspace . --model-key $mk --packs pack_a --max-examples 50 --n-null 10 --max-valid-per-cell 24 --tag newfam || echo "FAILED:$mk"
done
echo "NEWFAM_DONE"
