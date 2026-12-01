#!/bin/bash
# This project -- E2 small-checkpoint growth: extend a small-scale model_key pair
# (default: Qwen2.5 0.5B/1.5B) past the initial ~150-prompt screen, in batches of 60 ranks,
# until >=TARGET matched pairs (admissible at BOTH models) or the batch budget runs out.
#
# GENERALIZED version of run_e2_crossing_grow.sh (which is for the historical 1.5B/3B pair
# specifically and should NOT be touched -- it already produced a validated 151-pair result
# on the remote machine). This script is parametrized by MODEL_LO/MODEL_HI so it can grow
# ANY pair: the small-checkpoint pairs this was written for (Qwen 0.5B/1.5B, Pythia
# 410M/1B), or anything else.
#
# EFFICIENCY NOTE: e2_crossing_analysis.py discovers cells by globbing
# `*_<model_key>_pack_*_cases.csv` -- tag-agnostic (as long as the tag matches
# ALLOWED_TAG_RE: phase2/phase2ext/phase3/cross<N>/smallscreen<N>). This means if MODEL_HI
# already has extended coverage from an EARLIER growth run under a DIFFERENT tag (e.g.
# qwen_instruct_1_5b already has cross121..cross601 files from the 1.5B/3B growth), that
# data is picked up automatically with NO re-run needed. By default this script grows BOTH
# MODEL_LO and MODEL_HI each batch (always correct, safe default). If you know one side
# already has enough rank coverage (e.g. growing 0.5B/1.5B after the 1.5B/3B growth already
# extended 1.5B past rank 600), set GROW_MODELS to just the side that actually needs new
# inference, e.g.:
#   MODEL_LO=qwen_instruct_0_5b MODEL_HI=qwen_instruct_1_5b GROW_MODELS=qwen_instruct_0_5b \
#     bash run_e2_small_grow.sh
# This saves a full re-run of the model that's already covered.
#
# Ranks used here are NOT assumed to already be in prompts.jsonl -- like
# run_e2_crossing_grow.sh, this calls extend_prompts.py first, which is itself a hard safety
# gate (regenerates every rank already on disk from the deterministic generator and diffs
# field-by-field before writing anything).
#
# Usage:
#   bash run_e2_small_grow.sh                                   # defaults: Qwen 0.5B/1.5B
#   MODEL_LO=pythia_410m MODEL_HI=pythia_1b bash run_e2_small_grow.sh
# Tunables (env vars): MODEL_LO=qwen_instruct_0_5b MODEL_HI=qwen_instruct_1_5b
#   GROW_MODELS="$MODEL_LO $MODEL_HI" BATCH_SIZE=60 TARGET=100 MAX_BATCHES=26 N_NULL=12
#   START_RANK=20 (one past the default ~150-prompt screen's ranks 1-19)
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
OUT=custom_outputs
MODEL_LO=${MODEL_LO:-qwen_instruct_0_5b}
MODEL_HI=${MODEL_HI:-qwen_instruct_1_5b}
GROW_MODELS=${GROW_MODELS:-"$MODEL_LO $MODEL_HI"}
BATCH_SIZE=${BATCH_SIZE:-60}
TARGET=${TARGET:-100}
MAX_BATCHES=${MAX_BATCHES:-26}
N_NULL=${N_NULL:-12}
START_RANK=${START_RANK:-20}   # one past the default screen's ranks 1-19
TAG_PREFIX=${TAG_PREFIX:-smallscreen}
mkdir -p "$OUT" e1_logs
PROG=e1_logs/e2_small_grow_${MODEL_LO}_${MODEL_HI}_progress.log
echo "=== E2 small-checkpoint growth START $(date -u +%FT%TZ) pair=($MODEL_LO, $MODEL_HI) grow_models=[$GROW_MODELS] target=$TARGET ===" | tee -a "$PROG"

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
  "$PY" e2_crossing_analysis.py --workspace . --model-key-lo "$MODEL_LO" --model-key-hi "$MODEL_HI" --count-only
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
    echo "=== E2 small-checkpoint growth ABORTED $(date -u +%FT%TZ) ===" | tee -a "$PROG"
    exit "$rc"
  fi
  echo "[ok  ] $summ" | tee -a "$PROG"
}

count=$(matched_pair_count)
echo "[start] current matched-pair count ($MODEL_LO vs $MODEL_HI, all existing cells) = $count" | tee -a "$PROG"
if [ "$count" -ge "$TARGET" ]; then
  echo "[done] already at/above target ($count >= $TARGET) -- nothing to do" | tee -a "$PROG"
  exit 0
fi

results_start=$START_RANK
for i in $(seq 1 "$MAX_BATCHES"); do
  batch_start=$results_start
  new_max=$((batch_start + BATCH_SIZE - 1))
  tag="${TAG_PREFIX}${batch_start}"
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

  for mk in $GROW_MODELS; do
    run "$OUT/${tag}_${mk}_summary.json" \
      "$PY" phase2_finer_cut.py --workspace . --model-key "$mk" --packs pack_a pack_b \
        --min-rank "$batch_start" --max-examples "$new_max" --n-null "$N_NULL" \
        --max-valid-per-cell 120 --tag "$tag"
  done

  count=$(matched_pair_count)
  echo "[batch $i done] matched pairs so far ($MODEL_LO vs $MODEL_HI) = $count (target $TARGET)" | tee -a "$PROG"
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
"$PY" e2_crossing_analysis.py --workspace . --model-key-lo "$MODEL_LO" --model-key-hi "$MODEL_HI" --target "$TARGET" 2>&1 | tee -a "$PROG"

echo "=== E2 small-checkpoint growth DONE $(date -u +%FT%TZ) ===" | tee -a "$PROG"
touch "$OUT/E2_SMALL_GROW_${MODEL_LO}_${MODEL_HI}_DONE"
echo ""
echo "Full report: custom_outputs/e2_crossing_growth_report_${MODEL_LO}_vs_${MODEL_HI}.md"
