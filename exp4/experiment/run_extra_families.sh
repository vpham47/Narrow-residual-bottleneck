#!/bin/bash
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
OUT=custom_outputs
PROG=$OUT/extra_families_progress.log
echo "=== extra families START $(date -u +%FT%TZ) ===" >> "$PROG"
run () {
  local summ="$1"; shift
  [ -f "$summ" ] && { echo "[skip] $summ" >> "$PROG"; return 0; }
  echo "[run ] $(date -u +%T) :: $*" >> "$PROG"
  "$@" >> "$PROG" 2>&1
  [ $? -ne 0 ] && echo "[FAIL] $*" >> "$PROG" || echo "[ok  ] $summ" >> "$PROG"
}
# OLMo2-13B (pure-post) on real multi-hop QA — does it solve a NATURAL task even if it
# couldn't do the synthetic routing format? This is the pure-post family-hole test.
run "$OUT/ext5_hotpot_olmo2_it_13b_summary.json" \
  $PY ext5_task_diversity.py --workspace . --task hotpot --model-key olmo2_it_13b \
    --shards 0 1 --n-items 800 --max-valid 50 --n-null 12 --n-control 16 --max-cut 4 --tag ext5
# Mistral-Nemo-12B (pre-norm) — stronger pre-norm family than Mistral-7B-v0.3
run "$OUT/ext5_hotpot_mistral_nemo_it_summary.json" \
  $PY ext5_task_diversity.py --workspace . --task hotpot --model-key mistral_nemo_it \
    --shards 0 1 --n-items 700 --max-valid 50 --n-null 12 --n-control 16 --max-cut 4 --tag ext5
echo "=== extra families DONE $(date -u +%FT%TZ) ===" >> "$PROG"
touch "$OUT/EXTRA_FAMILIES_DONE"
