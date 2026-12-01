#!/bin/bash
# This project -- E2 small-checkpoint screen: does the 1.5B->3B early contraction replicate
# a step lower (0.5B->1.5B) and/or in a second family (Pythia)?
#
# Runs the STANDARD pipeline (admissibility, greedy dual-cut, size-matched null -- same
# tau_harm=0.20/theta=0.8 hardcoded defaults as every other run in this repo, unchanged) on
# ~150 prompts (ranks 1-MAX_RANK, both packs -> MAX_RANK*8 prompts) for four checkpoints:
#   - qwen_instruct_0_5b : one step below the existing Qwen2.5 1.5B/3B/7B/14B ladder
#   - pythia_410m, pythia_1b : an adjacent small-scale pair in a SECOND family (base model,
#     negative-control architecture per CLAUDE.md -- same GPT-NeoX-20B tokenizer already
#     validated at 1.4B+ in this repo)
#   - CHOICE4 (default llama32_it_1b; set CHOICE4=gemma2_it_2b to use that instead) : second
#     family anchor / the "one of Gemma2-2B / Llama-3.2-1B" choice. Defaulted to
#     Llama-3.2-1B-Instruct because it's the smaller of the two (matches the "small
#     checkpoint" theme) -- both are already fully configured in MODEL_SPECS, so switching
#     is a one-line env var, no code changes.
#
# All ranks used here (1..MAX_RANK, default 19 -> 19*2*4=152 prompts) are ALREADY inside
# prompts.jsonl (which covers ranks 1-60 on this machine) -- no extend_prompts.py call is
# needed, this only reads the existing deterministic prompt pool.
#
# After screening, this also runs the two requested contraction fits directly (no separate
# invocation needed):
#   - Qwen2.5 0.5B -> 1.5B (1.5B side already has ranks 1-120 from earlier work, so the
#     matched-pair pool is whatever of the ~19 new 0.5B ranks overlap prompts 1.5B already
#     covers -- which is all of them, since 1.5B's ranks 1-120 is a superset of ranks 1-19).
#   - Pythia 410M -> 1B (both sides are brand new here, so matched pairs = the overlap
#     within ranks 1-19 only).
# --target 0 is passed to both fits since there's no established target for these NEW pairs
# yet (unlike the historical 1.5B/3B >=150 or the 3B/7B ~100) -- this just reports whatever
# the ~150-prompt screen yields without a pass/fail gate. If the matched-pair count comes
# back too low to trust, use run_e2_small_grow.sh (parametrized growth driver) to extend
# ranks for that specific pair only, the same way run_e2_crossing_grow.sh did for 1.5B/3B.
#
# Usage: bash run_e2_small_screen.sh
# Tunables (env vars): MAX_RANK=19 N_NULL=12 CHOICE4=llama32_it_1b (or gemma2_it_2b)
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
OUT=custom_outputs
MAX_RANK=${MAX_RANK:-19}
N_NULL=${N_NULL:-12}
CHOICE4=${CHOICE4:-llama32_it_1b}
TAG=smallscreen
mkdir -p "$OUT" e1_logs
PROG=e1_logs/e2_small_screen_progress.log
echo "=== E2 small-checkpoint screen START $(date -u +%FT%TZ) (ranks 1-$MAX_RANK, ~$((MAX_RANK*8)) prompts/checkpoint, CHOICE4=$CHOICE4) ===" | tee -a "$PROG"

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
    echo "=== E2 small-checkpoint screen ABORTED $(date -u +%FT%TZ) ===" | tee -a "$PROG"
    exit "$rc"
  fi
  echo "[ok  ] $summ" | tee -a "$PROG"
}

for mk in qwen_instruct_0_5b pythia_410m pythia_1b "$CHOICE4"; do
  run "$OUT/${TAG}_${mk}_summary.json" \
    "$PY" phase2_finer_cut.py --workspace . --model-key "$mk" --packs pack_a pack_b \
      --min-rank 1 --max-examples "$MAX_RANK" --n-null "$N_NULL" --max-valid-per-cell 120 --tag "$TAG"
done

echo "" | tee -a "$PROG"
echo "=== per-checkpoint screening report ===" | tee -a "$PROG"
"$PY" e2_small_screen_report.py --workspace . --model-keys qwen_instruct_0_5b pythia_410m pythia_1b "$CHOICE4" 2>&1 | tee -a "$PROG"

echo "" | tee -a "$PROG"
echo "=== Qwen2.5 0.5B -> 1.5B contraction fit ===" | tee -a "$PROG"
"$PY" e2_crossing_analysis.py --workspace . --model-key-lo qwen_instruct_0_5b --model-key-hi qwen_instruct_1_5b --target 0 2>&1 | tee -a "$PROG"

echo "" | tee -a "$PROG"
echo "=== Pythia 410M -> 1B contraction fit ===" | tee -a "$PROG"
"$PY" e2_crossing_analysis.py --workspace . --model-key-lo pythia_410m --model-key-hi pythia_1b --target 0 2>&1 | tee -a "$PROG"

echo "=== E2 small-checkpoint screen DONE $(date -u +%FT%TZ) ===" | tee -a "$PROG"
touch "$OUT/E2_SMALL_SCREEN_DONE"
echo ""
echo "Screening report:        custom_outputs/e2_small_screen_report.md"
echo "0.5B->1.5B fit:           custom_outputs/e2_crossing_growth_report_qwen_instruct_0_5b_vs_qwen_instruct_1_5b.md"
echo "Pythia 410M->1B fit:      custom_outputs/e2_crossing_growth_report_pythia_410m_vs_pythia_1b.md"
