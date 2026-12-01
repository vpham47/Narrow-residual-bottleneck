#!/bin/bash
# This project -- E2 crossing-slope growth: grow the 1.5B/3B matched-pair pool past rank
# 120 in batches of 60 until >=150 matched pairs (prompts admissible -- valid_case &
# cut_found -- at BOTH 1.5B and 3B) are collected, or the batch budget runs out.
#
# ONLY 1.5B and 3B are run here (no 7B/14B). Same pipeline, same defaults as the existing
# ranks-1-120 runs: phase2_finer_cut.py's harm_threshold=0.20 (tau_harm) and thr=0.8
# (theta) are hardcoded function defaults, not CLI flags, so NOT passing them here means
# they are unchanged. --n-null 12 matches the n_null used for the existing phase2ext
# (ranks 61-120) extension, for comparability.
#
# Each batch:
#   1. extend_prompts.py grows prompts.jsonl to the new max rank. It is itself a hard
#      safety gate: it regenerates every rank already on disk from the SAME deterministic
#      generator (a pure function of pack/family/rank) and diffs field-by-field before
#      writing anything -- if that check fails, extend_prompts.py aborts with a nonzero
#      exit code and this script stops immediately (see the reproducibility check it
#      prints; do not proceed past a failure here).
#   2. phase2_finer_cut.py runs 1.5B then 3B over ONLY the new rank range (--min-rank /
#      --max-examples), tagged "cross<batch_start_rank>" so it writes NEW cell CSVs
#      (custom_outputs/cross<N>_qwen_instruct_{1_5b,3b}_pack_{a,b}_cases.csv) rather than
#      overwriting anything.
#   3. e2_crossing_analysis.py --count-only reports the CURRENT total matched-pair count
#      across every 1.5B/3B cell file on disk (original ranks 1-120 + all batches so far,
#      auto-discovered by filename) -- the loop stops as soon as that count >= TARGET.
#
# Resumable: re-running this script re-derives the current prompts.jsonl rank and the next
# un-covered results rank each iteration, and skips any batch whose _summary.json already
# exists, so a partial/interrupted run can just be re-invoked.
#
# IMPORTANT rank-tracking subtlety, verified against this repo's actual on-disk state:
# prompts.jsonl on disk may lag behind what has already been RESULT-processed for 1.5B/3B.
# In this repo, prompts.jsonl currently only contains ranks 1-60, even though the existing
# phase2ext_qwen_instruct_{1_5b,3b}_pack_*_cases.csv result files already cover ranks
# 61-120 (those results/prompts were produced in a different run and only the CSVs were
# carried over here). This is safe -- build_case_row is a pure deterministic function of
# (pack, family, rank), so extend_prompts.py will transparently regenerate ranks 61-120
# byte-identical to what already produced the existing results the first time it's asked to
# grow past rank 60 -- but it means the batch loop must NOT assume "prompts.jsonl's current
# max rank" is where new batches should start. Two separate counters are tracked:
#   - prompts_max  (from current_max_rank, i.e. what's physically in prompts.jsonl right
#     now) is passed as --old-max-rank to extend_prompts.py, which is what its internal
#     reproducibility safety check actually needs.
#   - START_RANK (env var, default 121) is where the first NEW phase2_finer_cut.py batch
#     starts -- i.e. one past the highest rank already covered by existing 1.5B/3B result
#     cells. Change this if your prompts.jsonl/results state differs (e.g. re-run
#     `e2_crossing_analysis.py --workspace .` and check step1's original_cells rank range,
#     or just grep example_rank max across the phase2ext 1.5B/3B CSVs).
#
# Usage: bash run_e2_crossing_grow.sh
# Tunables (env vars): BATCH_SIZE=60 TARGET=150 MAX_BATCHES=26 N_NULL=12 START_RANK=121
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
OUT=custom_outputs
BATCH_SIZE=${BATCH_SIZE:-60}
TARGET=${TARGET:-150}
MAX_BATCHES=${MAX_BATCHES:-26}   # 26*60=1560 new prompts, above the task's ~1500 estimate at ~8% joint admissibility
N_NULL=${N_NULL:-12}
START_RANK=${START_RANK:-121}    # one past the highest rank already covered by existing 1.5B/3B results (60+60=120 -> 121); see note above
mkdir -p "$OUT" e1_logs
PROG=e1_logs/e2_crossing_grow_progress.log
echo "=== E2 crossing-slope growth START $(date -u +%FT%TZ) (target=$TARGET pairs, batch_size=$BATCH_SIZE, max_batches=$MAX_BATCHES) ===" | tee -a "$PROG"

current_max_rank () {
  "$PY" - <<'PYEOF'
import json
mx = 0
with open("prompts.jsonl", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        mx = max(mx, int(r["example_rank"]))
print(mx)
PYEOF
}

matched_pair_count () {
  "$PY" e2_crossing_analysis.py --workspace . --count-only
}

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
    echo "=== E2 crossing-slope growth ABORTED $(date -u +%FT%TZ) ===" | tee -a "$PROG"
    exit "$rc"
  fi
  echo "[ok  ] $summ" | tee -a "$PROG"
}

count=$(matched_pair_count)
echo "[start] current matched-pair count (1.5B/3B, all existing cells) = $count" | tee -a "$PROG"
if [ "$count" -ge "$TARGET" ]; then
  echo "[done] already at/above target ($count >= $TARGET) -- nothing to do" | tee -a "$PROG"
  exit 0
fi

results_start=$START_RANK
for i in $(seq 1 "$MAX_BATCHES"); do
  batch_start=$results_start
  new_max=$((batch_start + BATCH_SIZE - 1))
  tag="cross${batch_start}"
  echo "" | tee -a "$PROG"
  echo "--- batch $i: ranks ${batch_start}-${new_max} (tag=${tag}) ---" | tee -a "$PROG"

  prompts_max=$(current_max_rank)
  if [ "$prompts_max" -lt "$new_max" ]; then
    echo "[extend] prompts.jsonl currently covers ranks 1-${prompts_max}; growing to rank ${new_max} ..." | tee -a "$PROG"
    "$PY" extend_prompts.py --old-max-rank "$prompts_max" --new-max-rank "$new_max" 2>&1 | tee -a "$PROG"
    rc=${PIPESTATUS[0]}
    if [ "$rc" -ne 0 ]; then
      echo "[FAIL] extend_prompts.py aborted (rc=$rc) for batch ${tag} -- see the reproducibility-check output above. Stopping; nothing from this batch was written." | tee -a "$PROG"
      exit "$rc"
    fi
  else
    echo "[extend] prompts.jsonl already covers rank ${new_max} (has 1-${prompts_max}) -- skipping extend_prompts.py" | tee -a "$PROG"
  fi

  for mk in qwen_instruct_1_5b qwen_instruct_3b; do
    run "$OUT/${tag}_${mk}_summary.json" \
      "$PY" phase2_finer_cut.py --workspace . --model-key "$mk" --packs pack_a pack_b \
        --min-rank "$batch_start" --max-examples "$new_max" --n-null "$N_NULL" \
        --max-valid-per-cell 120 --tag "$tag"
  done

  count=$(matched_pair_count)
  echo "[batch $i done] matched pairs so far (1.5B/3B) = $count (target $TARGET)" | tee -a "$PROG"
  if [ "$count" -ge "$TARGET" ]; then
    echo "[done] reached target: $count >= $TARGET after batch $i (ranks up to $new_max)" | tee -a "$PROG"
    break
  fi
  results_start=$((new_max + 1))
  if [ "$i" -eq "$MAX_BATCHES" ]; then
    echo "[budget exhausted] $MAX_BATCHES batches run, matched pairs = $count (target $TARGET NOT reached). Increase MAX_BATCHES to keep going, or accept the current pool." | tee -a "$PROG"
  fi
done

echo "" | tee -a "$PROG"
echo "=== running full e2_crossing_analysis.py report ===" | tee -a "$PROG"
"$PY" e2_crossing_analysis.py --workspace . 2>&1 | tee -a "$PROG"

echo "=== E2 crossing-slope growth DONE $(date -u +%FT%TZ) ===" | tee -a "$PROG"
touch "$OUT/E2_CROSSING_GROW_DONE"
echo ""
echo "Full report: custom_outputs/e2_crossing_growth_report.json"
