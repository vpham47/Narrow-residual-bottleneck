#!/bin/bash
# This project -- E2: extend the Qwen2.5 ladder (ranks 61-120), Qwen2.5 ONLY, no new models.
#
# experiment_plan.md's own E2 protocol asks to "expand the Qwen2.5 ladder toward ~300+
# matched prompts (roughly double current 153)". prompts.jsonl only has 60 unique ranks
# (every existing run already uses the whole pool), so this generates NEW synthetic ranks
# (61-120, doubling the pool) via the existing deterministic generator, then reprocesses
# ONLY the new ranks through the SAME four already-downloaded Qwen2.5 checkpoints
# (1.5B/3B/7B/14B) -- no new model, no recomputing ranks you already have.
#
# Safety: extend_prompts.py verifies the generator reproduces every existing rank
# byte-for-byte before writing anything (already verified locally: 480/480 rows, 0
# mismatches), and backs up the original prompts.jsonl regardless.
#
# Usage: bash run_e2_qwen_extend.sh
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
OUT=custom_outputs
mkdir -p "$OUT" e1_logs
PROG=e1_logs/e2_qwen_extend_progress.log
echo "=== Qwen2.5 ladder extension START $(date -u +%FT%TZ) ===" | tee -a "$PROG"

if [ -f prompts.jsonl.bak_before_extend ]; then
  echo "[skip] prompts.jsonl already extended (backup exists) -- not regenerating" | tee -a "$PROG"
else
  echo "[extend] generating new ranks 61-120 ..." | tee -a "$PROG"
  "$PY" extend_prompts.py --new-max-rank 120 2>&1 | tee -a "$PROG"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then
    echo "[FAIL] extend_prompts.py aborted (rc=$rc) -- see output above. Nothing else will run." | tee -a "$PROG"
    exit "$rc"
  fi
fi

run () {
  local summ="$1"; shift
  if [ -f "$summ" ]; then
    echo "[skip] $summ already exists" | tee -a "$PROG"
    return 0
  fi
  echo "[run ] $(date -u +%T) :: $*" | tee -a "$PROG"
  "$@" 2>&1 | tee -a "$PROG"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then
    echo "[FAIL] rc=$rc :: $*" | tee -a "$PROG"
    echo "=== Qwen2.5 ladder extension ABORTED $(date -u +%FT%TZ) ===" | tee -a "$PROG"
    exit "$rc"
  fi
  echo "[ok  ] $summ" | tee -a "$PROG"
}

for mk in qwen_instruct_1_5b qwen_instruct_3b qwen_instruct_7b qwen_instruct_14b; do
  run "$OUT/phase2ext_${mk}_summary.json" \
    "$PY" phase2_finer_cut.py --workspace . --model-key "$mk" --packs pack_a pack_b \
      --min-rank 61 --max-examples 120 --n-null 12 --max-valid-per-cell 120 --tag phase2ext
done

echo "=== all 4 Qwen extension cells done -- recomputing combined within-prompt FE ===" | tee -a "$PROG"
"$PY" qwen_ladder_extended_fe.py 2>&1 | tee -a "$PROG"

echo "=== Qwen2.5 ladder extension DONE $(date -u +%FT%TZ) ===" | tee -a "$PROG"
touch "$OUT/E2_QWEN_EXTEND_DONE"
echo ""
echo "Full results: analysis/qwen_ladder_extended_fe.md (+ .json)"
