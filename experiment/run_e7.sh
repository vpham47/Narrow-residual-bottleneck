#!/bin/bash
# This project -- E7: non-greedy search comparison. experiment_plan.md, Tier 3, E7.
#
# Closes: "your greedy tightness check only covers k<=3, a biased subsample where greedy is
# easiest to get right." Runs the same synthetic controlled benchmark object the original
# greedy-optimality check used (Qwen2.5-7B), and adds:
#   1. Beam search (width=8) vs. plain greedy -- distribution of size differences.
#   2. The exhaustive true-minimum check extended from k<=3 to k<=5.
#
# Medium-High cost per the plan (beam search is ~beam_width x greedy's cost; the extended
# exhaustive check adds more for the (rarer) k=4/5 cases) -- kept to a modest subsample
# (--max-valid-per-cell 40) per the plan's own "on a subsample" framing.
#
# Usage: bash run_e7.sh
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
OUT=custom_outputs
mkdir -p "$OUT" e1_logs
PROG=e1_logs/e7_progress.log
echo "=== E7 non-greedy search comparison run START $(date -u +%FT%TZ) ===" | tee -a "$PROG"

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
    echo "=== E7 run ABORTED $(date -u +%FT%TZ) ===" | tee -a "$PROG"
    exit "$rc"
  fi
  echo "[ok  ] $summ" | tee -a "$PROG"
}

run "$OUT/e7_qwen_instruct_7b_summary.json" \
  "$PY" e7_nongreedy_search.py --workspace . --model-key qwen_instruct_7b --packs pack_a pack_b \
    --max-examples 60 --max-valid-per-cell 40 --beam-width 8 --max-combos 5000 \
    --max-k-checked 5 --tag e7

echo "=== E7 DONE $(date -u +%FT%TZ) ===" | tee -a "$PROG"
touch "$OUT/E7_RUN_DONE"
echo ""
echo "Per-cell summary: custom_outputs/e7_qwen_instruct_7b_summary.json"
echo "Per-case CSVs:    custom_outputs/e7_qwen_instruct_7b_pack_{a,b}_cases.csv"
echo ""
echo "Look at: beam_strictly_smaller_rate, mean_size_diff_greedy_minus_beam, and"
echo "greedy_true_min_rate_by_k (especially the '4' and '5' keys -- new, weren't checked before)."
