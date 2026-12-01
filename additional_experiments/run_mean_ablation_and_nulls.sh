#!/usr/bin/env bash
# Mean ablation and changed-position nulls. Single GPU, one model at a time.
#
#   bash run_mean_ablation_and_nulls.sh                          # everything, then outputs/R2_RESULTS.md
#   STAGES="meanabl summarize" bash run_mean_ablation_and_nulls.sh
#   STAGES="ctrl" CELLS="squad:qwen_instruct_7b nq:gemma2_it_9b" bash run_mean_ablation_and_nulls.sh
#
# Stages:
#   meanabl     mean ablation at the cut (controlled benchmark). Needs the held-out-run outputs
#                    outputs/exp1_<model>_<pack>.jsonl (the cuts). ~15-30 min per cell.
#   ctrl        Table 5 cells rerun with nulls from positions the corruption changes.
#                    ~20-60 min per cell (HotpotQA and OLMo2 are the slow ones).
#   summarize        -> outputs/R2_RESULTS.md (+ RISK FLAGS). CPU only.
# Everything is resumable: rerunning skips finished cases.
set -uo pipefail
cd "$(dirname "$0")"
HERE="$(pwd)"
PY="${PYTHON:-python3}"
export EXP_DIR="${EXP_DIR:-$HERE/../experiment}"
export R1_OUT="${R1_OUT:-$HERE/outputs}"
export R2_OUT="${R2_OUT:-$HERE/outputs}"
export TOKENIZERS_PARALLELISM=false
STAGES="${STAGES:-meanabl ctrl summarize}"
# task:model[:max_valid_per_shard[:shards[:n_items]]]  (Table 5 cells, cheapest first)
CELLS="${CELLS:-squad:qwen_instruct_7b:40:0,1:500 squad:gemma2_it_9b:40:0,1:500 nq:qwen_instruct_7b:40:0:400 nq:gemma2_it_9b:40:0:400 hotpot:qwen_instruct_7b:30:0,1:700 gsm8k:qwen_instruct_7b:30:0,1:700 hotpot:olmo2_it_13b:25:0,1:800}"
LOG="$R2_OUT/logs"
mkdir -p "$LOG"
STATUS="$LOG/status.txt"
echo "=== run_mean_ablation_and_nulls.sh start $(date)  STAGES=[$STAGES] ===" | tee -a "$STATUS"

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

# ---- preflight
[ -d "$EXP_DIR" ] || { echo "PREFLIGHT: EXP_DIR not found: $EXP_DIR" | tee -a "$STATUS"; exit 1; }
for f in custom_experiment.py phase2_finer_cut.py ext4b_freeform_qa.py ext5_task_diversity.py prompts.jsonl; do
  [ -f "$EXP_DIR/$f" ] || { echo "PREFLIGHT: missing $EXP_DIR/$f" | tee -a "$STATUS"; exit 1; }
done
[ -f "$HERE/r1_common.py" ] || { echo "PREFLIGHT: missing r1_common.py" | tee -a "$STATUS"; exit 1; }
n_r1=$(ls "$R1_OUT"/exp1_*.jsonl 2>/dev/null | wc -l)
echo "PREFLIGHT: EXP_DIR=$EXP_DIR  R1_OUT=$R1_OUT ($n_r1 exp1 files)  R2_OUT=$R2_OUT" | tee -a "$STATUS"
if has meanabl && [ "$n_r1" -eq 0 ]; then
  echo "PREFLIGHT: no held-out-run exp1 outputs, skipping meanabl" | tee -a "$STATUS"
  STAGES="$(echo " $STAGES " | sed 's/ meanabl / /')"
fi

# ---- stage meanabl
if has meanabl; then
  for cell in qwen_instruct_7b:pack_a qwen_instruct_7b:pack_b qwen_instruct_14b:pack_a gemma2_it_9b:pack_a; do
    mk="${cell%%:*}"; pk="${cell##*:}"
    [ -f "$R1_OUT/exp1_${mk}_${pk}.jsonl" ] || { echo "    skip meanabl $cell (no held-out-run file)" | tee -a "$STATUS"; continue; }
    run "meanabl_${mk}_${pk}" $PY r2_exp1_mean_ablation.py --model-key "$mk" --packs "$pk" --m 24 --batch 8
  done
fi

# ---- stage ctrl
if has ctrl; then
  for cell in $CELLS; do
    IFS=: read -r task mk mv sh ni <<< "$cell"
    mv="${mv:-40}"; sh="${sh:-0,1}"; ni="${ni:-600}"
    run "ctrl_${task}_${mk}" $PY r2_exp2_changed_controls.py --task "$task" --model-key "$mk" \
        --shards ${sh//,/ } --max-valid "$mv" --n-items "$ni" --n-null 20 --n-null-old 5 --near-window 10
  done
fi

if has summarize; then
  run summarize $PY r2_summarize.py
fi
echo "=== run_mean_ablation_and_nulls.sh done $(date) ===" | tee -a "$STATUS"
echo "Results: $R2_OUT/R2_RESULTS.md   (stage log: $STATUS)"
