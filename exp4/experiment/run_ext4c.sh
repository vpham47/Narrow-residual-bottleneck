#!/bin/bash
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
for mk in qwen_instruct_7b qwen_instruct_14b gemma2_it_9b; do
  if [ -f custom_outputs/ext4c_${mk}_summary.json ]; then echo "[skip] $mk"; continue; fi
  echo "##### ext4c $mk #####"
  $PY ext4c_freeform_qa_pool.py --workspace . --model-key $mk --shards 0 1 \
    --n-items 500 --max-valid 80 --n-null 12 --n-control 12 --max-cut 4 --tag ext4c || echo "FAIL:$mk"
done
echo "EXT4C_DONE"
