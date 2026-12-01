#!/usr/bin/env bash
# Integrated gradients re-scored with 256 steps. Needs the round-1 outputs (outputs/exp1_*.jsonl) already in place.
#
#   bash run_ig_256_steps.sh                         # everything, then outputs/R1_ROUND2.md
#   STAGES="igfix summarize" bash run_ig_256_steps.sh
#
# Stages:
#   igfix  re-score ONLY the integrated-gradients baseline with 256 steps on the round-1 cases
#          (same cases, same k, same held-out counterfactuals). ~1-1.5 h for 4 cells.
#   summarize -> outputs/R1_ROUND2.md (+ RISK FLAGS)
set -uo pipefail
cd "$(dirname "$0")"
HERE="$(pwd)"
PY="${PYTHON:-python3}"
export EXP_DIR="${EXP_DIR:-$HERE/../experiment}"
export R1_OUT="${R1_OUT:-$HERE/outputs}"
export TOKENIZERS_PARALLELISM=false
STAGES="${STAGES:-igfix summarize}"
LOG="$R1_OUT/logs"
mkdir -p "$LOG"
STATUS="$LOG/status_round2.txt"
echo "=== run_ig_256_steps.sh start $(date)  STAGES=[$STAGES] ===" | tee -a "$STATUS"

run () {
  local label="$1"; shift
  echo ">>> [$label] $(date +%H:%M:%S)  $*" | tee -a "$STATUS"
  "$@" > "$LOG/$label.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then echo "    [$label] OK $(date +%H:%M:%S)" | tee -a "$STATUS"
  else echo "    [$label] FAILED rc=$rc (see $LOG/$label.log; tail below)" | tee -a "$STATUS"; tail -n 15 "$LOG/$label.log" | tee -a "$STATUS"; fi
  return 0
}
has () { case " $STAGES " in *" $1 "*) return 0;; *) return 1;; esac; }

n_r1=$(ls "$R1_OUT"/exp1_*.jsonl 2>/dev/null | wc -l)
echo "PREFLIGHT: $n_r1 round-1 exp1 files in $R1_OUT" | tee -a "$STATUS"
if has igfix && [ "$n_r1" -eq 0 ]; then
  echo "PREFLIGHT: no round-1 exp1 outputs; run run_heldout_and_baselines.sh first (skipping igfix)" | tee -a "$STATUS"
  STAGES="$(echo " $STAGES " | sed 's/ igfix / /')"
fi

# ---- stage igfix: IG with 256 steps on the round-1 cases
if has igfix; then
  for cell in qwen_instruct_7b:pack_a qwen_instruct_7b:pack_b qwen_instruct_14b:pack_a gemma2_it_9b:pack_a; do
    mk="${cell%%:*}"; pk="${cell##*:}"
    [ -f "$R1_OUT/exp1_${mk}_${pk}.jsonl" ] || { echo "    skip igfix $cell (no round-1 file)" | tee -a "$STATUS"; continue; }
    run "igfix_${mk}_${pk}" $PY r1_exp1b_ig_rerun.py --model-key "$mk" --packs "$pk" --in-tag exp1 --ig-steps 256 --ig-batch 4
  done
fi

if has summarize; then
  run summarize_round2 $PY r1_summarize_round2.py
fi
echo "=== run_ig_256_steps.sh done $(date) ===" | tee -a "$STATUS"
echo "Results: $R1_OUT/R1_ROUND2.md   (stage log: $STATUS)"
