#!/bin/bash
# This project -- E2 (fourth ladder), STEP 2: OLMo2 span (7B -> 13B), full run.
#
# Tests the distillation hypothesis: Gemma2 and Llama3.x's smaller checkpoints are built via
# knowledge distillation / structured pruning from a fixed larger teacher (a different
# training objective than independent per-size pretraining), and neither shows the
# capability-narrowing law. Qwen2.5 (independently pretrained per size) does. OLMo2 is also
# independently pretrained at every size (no cross-size distillation, Allen AI's explicit
# design principle) -- a third test of whether TRAINING METHOD, not family identity, is the
# real moderator of claim 4.
#
# Restricted to mode_pick + route_pick throughout (the families OLMo2 can actually solve
# under this prompt format -- analysis/site_audit_results.md Finding 2: OLMo2's exclusion
# from all-families runs was a capability/format artifact, not a missing mechanism).
#
# RUN run_e2_olmo_diagnostic.sh FIRST. It checks whether OLMo2-7B (untested in this repo)
# behaves like OLMo2-13B (already validated at "half") or like Llama-3.1-8B (silently needed
# a different layer). Default layer here is "half"; override with:
#   LAYER=quarter bash run_e2_olmo.sh
# if the diagnostic says otherwise.
#
# POWER FIX (2026-07-06): --max-valid-per-cell raised 60 -> 120. The restricted
# (mode_pick+route_pick) pool is 120 rows/pack, and the first run only needed 87/120 rows
# in 13B/pack_a to hit the old 60-case cap -- the OLMo2 ladder's real result (beta=+0.77,
# p=0.268, CI spans zero) is underpowered because it only had 29 matched prompts, not
# because the effect is small; this uses the rest of the already-available pool with the
# SAME already-downloaded checkpoints, no new model needed. If you already ran this once,
# archive the old results first (same skip-if-done logic as every other E2 script):
#   mkdir -p custom_outputs/olmoladder_lowpower_INVALID && \
#   mv custom_outputs/olmoladder_*_shard*.csv custom_outputs/olmoladder_*_summary.json \
#      custom_outputs/olmoladder_lowpower_INVALID/ 2>/dev/null
#
# Usage: bash run_e2_olmo.sh
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
LAYER=${LAYER:-half}
OUT=custom_outputs
mkdir -p "$OUT" e1_logs
PROG=e1_logs/e2_olmo_progress.log
echo "=== E2 OLMo2 ladder run START $(date -u +%FT%TZ) (layer=$LAYER) ===" | tee -a "$PROG"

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
    echo "=== E2 OLMo2 run ABORTED $(date -u +%FT%TZ) ===" | tee -a "$PROG"
    exit "$rc"
  fi
  echo "[ok  ] $summ" | tee -a "$PROG"
}

for mk in olmo2_it_7b olmo2_it_13b; do
  run "$OUT/olmoladder_${mk}_summary.json" \
    "$PY" phase2_finer_cut.py --workspace . --model-key "$mk" --packs pack_a pack_b \
      --families mode_pick route_pick --max-examples 240 --n-null 12 \
      --max-valid-per-cell 120 --layer-label "$LAYER" --tag olmoladder
done

echo "=== both OLMo2 cells done -- running within-prompt FE across the ladder ===" | tee -a "$PROG"
"$PY" olmo_fe.py 2>&1 | tee -a "$PROG"

echo "=== E2 OLMo2 ladder DONE $(date -u +%FT%TZ) ===" | tee -a "$PROG"
touch "$OUT/E2_OLMO_RUN_DONE"
echo ""
echo "Full results: analysis/olmo_fe.md (+ analysis/olmo_fe.json)"
