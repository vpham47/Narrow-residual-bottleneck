#!/usr/bin/env bash
# Held-out tests, baselines, examples, and layer overlap: runs everything, then writes outputs/R1_RESULTS.md.
#
#   bash run_heldout_and_baselines.sh                 # full run (sequential, one GPU, resumable)
#   SMOKE=1 bash run_heldout_and_baselines.sh         # 5-10 min plumbing check, writes to outputs_smoke/
#   STAGES="exp1 summarize" bash run_heldout_and_baselines.sh   # run selected stages only
#
# Stages, in priority order (most important first):
#   exp3a    CPU: rendered controlled examples + "cut == task ground truth" table
#   exp1    cut vs 10 causal/attribution baselines; ground truth, held-out CFs, steering
#   exp2    which positions form the cut at each depth (overlap + migration)
#   exp3b   real-text SQuAD examples, found vs not found (+ why)
#   summarize -> outputs/R1_RESULTS.md (tables + RISK FLAGS)
#
# Env: PYTHON (default python3), EXP_DIR (default ../experiment), EXP4_DIR (default
# ../exp4/experiment), R1_OUT (default ./outputs). Each python stage is resumable: rerunning
# skips cases already written (exp3b and exp3a are cheap and simply rerun).
set -uo pipefail
cd "$(dirname "$0")"
HERE="$(pwd)"
PY="${PYTHON:-python3}"
export EXP_DIR="${EXP_DIR:-$HERE/../experiment}"
export EXP4_DIR="${EXP4_DIR:-$HERE/../exp4/experiment}"
export TOKENIZERS_PARALLELISM=false
SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = "1" ]; then
  export R1_OUT="${R1_OUT:-$HERE/outputs_smoke}"
else
  export R1_OUT="${R1_OUT:-$HERE/outputs}"
fi
STAGES="${STAGES:-exp3a exp1 exp2 exp3b summarize}"
LOG="$R1_OUT/logs"
mkdir -p "$LOG"
STATUS="$LOG/status.txt"
echo "=== run_heldout_and_baselines.sh start $(date)  SMOKE=$SMOKE  STAGES=[$STAGES] ===" | tee -a "$STATUS"

# ---------------------------------------------------------------- settings
if [ "$SMOKE" = "1" ]; then
  E1="--max-valid 2 --n-cf 2 --n-null 4 --n-null-ho 4 --ig-steps 4 --ig-batch 2"
  E2="--max-valid 1 --layer-fracs 0.25 0.5 0.75 --p2-max 2"
  E3B="--max-valid 2 --n-items 60"
  E4="--max-valid 1 --n-null 2 --max-cut 4"
  E1_CELLS="qwen_instruct_7b:pack_a"
  E2_CELLS="qwen_instruct_7b:pack_a"
  E3B_MODELS="qwen_instruct_7b"
  E4_CELLS="qwen_instruct_7b:pack_a"
else
  E1="--max-valid 60 --n-cf 4 --n-null 40 --n-null-ho 20 --ig-steps 32 --ig-batch 4"
  E2="--max-valid 20 --p2-max 3"
  E3B="--max-valid 40 --n-items 500"
  E4="--max-valid 40 --n-null 12 --max-cut 10 --top-k-pool 40"
  E1_CELLS="qwen_instruct_7b:pack_a qwen_instruct_7b:pack_b qwen_instruct_14b:pack_a gemma2_it_9b:pack_a"
  E2_CELLS="qwen_instruct_7b:pack_a qwen_instruct_7b:pack_b gemma2_it_9b:pack_a"
  E3B_MODELS="qwen_instruct_7b gemma2_it_9b"
  E4_CELLS="qwen_instruct_7b:pack_a gemma2_it_9b:pack_a"
fi

run () {  # run <stage-label> <cmd...>; never aborts the whole script
  local label="$1"; shift
  echo ">>> [$label] $(date +%H:%M:%S)  $*" | tee -a "$STATUS"
  "$@" > "$LOG/$label.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then echo "    [$label] OK $(date +%H:%M:%S)" | tee -a "$STATUS"
  else echo "    [$label] FAILED rc=$rc (see $LOG/$label.log; tail below)" | tee -a "$STATUS"; tail -n 15 "$LOG/$label.log" | tee -a "$STATUS"; fi
  return 0
}

# ---------------------------------------------------------------- preflight
fail=0
for f in "$EXP_DIR/prompts.jsonl" "$EXP_DIR/custom_experiment.py" "$EXP_DIR/phase2_finer_cut.py" \
         "$EXP_DIR/ext4b_freeform_qa.py"; do
  if [ ! -f "$f" ]; then echo "PREFLIGHT: missing $f" | tee -a "$STATUS"; fail=1; fi
done
for f in "$EXP4_DIR/ext2_writer_unit_cut.py" "$EXP4_DIR/custom_experiment.py" "$EXP4_DIR/prompts.jsonl"; do
  if [ ! -f "$f" ]; then
    echo "PREFLIGHT: missing $f" | tee -a "$STATUS"; fail=1
  fi
done
if [ ! -f "$EXP_DIR/custom_outputs/phase2_qwen_instruct_7b_pack_a_cases.csv" ]; then
  echo "PREFLIGHT: warning: submission case files not found under $EXP_DIR/custom_outputs (exp3a and the reproduction check need them)" | tee -a "$STATUS"
fi
$PY - <<'EOF' 2>&1 | tee -a "$STATUS"
import torch, transformers
print(f"PREFLIGHT: torch {torch.__version__}, transformers {transformers.__version__}, "
      f"cuda {torch.cuda.is_available()}, gpus {torch.cuda.device_count()}"
      + (f", {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
try:
    import datasets; print(f"PREFLIGHT: datasets {datasets.__version__}")
except Exception as e:
    print(f"PREFLIGHT: datasets not importable ({e}); exp3b (SQuAD) will fail")
EOF
if [ $fail -ne 0 ]; then echo "PREFLIGHT failed: set EXP_DIR / EXP4_DIR" | tee -a "$STATUS"; exit 1; fi

has () { case " $STAGES " in *" $1 "*) return 0;; *) return 1;; esac; }

# ---------------------------------------------------------------- stages
if has exp3a; then
  run exp3a $PY r1_exp3a_examples_controlled.py
fi

if has exp1; then
  for cell in $E1_CELLS; do
    mk="${cell%%:*}"; pk="${cell##*:}"
    run "exp1_${mk}_${pk}" $PY r1_exp1_baselines_heldout.py --model-key "$mk" --packs "$pk" $E1
  done
fi

if has exp2; then
  for cell in $E2_CELLS; do
    mk="${cell%%:*}"; pk="${cell##*:}"
    run "exp2_${mk}_${pk}" $PY r1_exp2_layer_migration.py --model-key "$mk" --packs "$pk" $E2
  done
fi

if has exp3b; then
  for mk in $E3B_MODELS; do
    run "exp3b_${mk}" $PY r1_exp3b_examples_squad.py --model-key "$mk" $E3B
  done
fi

if has summarize; then
  run summarize $PY r1_summarize.py
fi

echo "=== run_heldout_and_baselines.sh done $(date) ===" | tee -a "$STATUS"
echo "Results: $R1_OUT/R1_RESULTS.md   (stage log: $STATUS)"
