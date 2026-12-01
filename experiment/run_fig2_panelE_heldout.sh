#!/bin/bash
# Figure 2, Panel E -- held-out replication (GPU, run on HPC).
#
# Every cell reported anywhere in this paper -- synthetic and real-data alike -- is data
# the method was developed and tuned against. This script produces the one panel that
# isn't: a genuinely fresh, never-before-analyzed slice of the controlled benchmark, run
# through the exact same pipeline (phase2_finer_cut.py, same threshold, same n_null, same
# admissibility filter) with zero tuning, so its cut-found / null-qualify rates can be
# compared directly against the primary Table-1 cells.
#
# Why ranks 121-180 (not 61-120): custom_outputs/ already contains phase2ext_qwen_*
# artifacts from ranks 61-120 -- leftovers from a prior (now-reverted) scaling-ladder run
# that is no longer part of the paper. prompts.jsonl on disk currently only has ranks
# 1-60 (verified against git: clean, untouched). To avoid ANY ambiguity about whether
# 61-120 was "seen" by anything, this held-out sample uses ranks 121-180, which have
# never been generated, scored, or looked at by anyone, on any model, in this repo.
#
# extend_prompts.py regenerates ranks 1..120 from the same deterministic generator and
# diffs them byte-for-byte against what's on disk before writing anything -- if that gate
# fails, this script aborts and prompts.jsonl is left untouched.
#
# Cost: same pipeline as the existing Table-1 primary-cell runs, on 60 new ranks (vs. the
# 60-100 valid cases per cell already reported) -- roughly one more primary-cell run's
# worth of GPU time per model. Requires a GPU; do NOT run this in a CPU-only environment.
#
# Usage (edit PYTHON= if your HPC's venv/module python isn't just `python3`):
#   bash run_fig2_panelE_heldout.sh
# Or under SLURM, wrap it, e.g.:
#   sbatch --gres=gpu:1 --mem=64G --time=06:00:00 --wrap="bash run_fig2_panelE_heldout.sh"

set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
OUT=custom_outputs
mkdir -p "$OUT" e1_logs
PROG=e1_logs/fig2_panelE_heldout_progress.log
echo "=== Figure 2 Panel E: held-out replication START $(date -u +%FT%TZ) ===" | tee -a "$PROG"

if [ ! -f prompts.jsonl.bak_before_fig2e_extend ]; then
  cp prompts.jsonl prompts.jsonl.bak_before_fig2e_extend
  echo "[backup] saved prompts.jsonl.bak_before_fig2e_extend" | tee -a "$PROG"
fi

echo "[extend] generating held-out ranks 121-180 (verifies 1-120 reproduce byte-for-byte first) ..." | tee -a "$PROG"
"$PY" extend_prompts.py --new-max-rank 180 2>&1 | tee -a "$PROG"
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then
  echo "[FAIL] extend_prompts.py aborted (rc=$rc) -- reproducibility gate failed or write error." | tee -a "$PROG"
  echo "        prompts.jsonl was NOT modified if the gate failed. Nothing else will run." | tee -a "$PROG"
  exit "$rc"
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
    echo "=== Panel E held-out replication ABORTED $(date -u +%FT%TZ) ===" | tee -a "$PROG"
    exit "$rc"
  fi
  echo "[ok  ] $summ" | tee -a "$PROG"
}

# Matches Table 1's five primary cells exactly (model, packs, n_null, max-valid-per-cell),
# restricted to the held-out rank range via --min-rank/--max-examples.
run "$OUT/fig2eheldout_qwen_instruct_7b_summary.json" \
  "$PY" phase2_finer_cut.py --workspace . --model-key qwen_instruct_7b --packs pack_a pack_b \
    --min-rank 121 --max-examples 180 --n-null 12 --max-valid-per-cell 100 --tag fig2eheldout

run "$OUT/fig2eheldout_qwen_instruct_14b_summary.json" \
  "$PY" phase2_finer_cut.py --workspace . --model-key qwen_instruct_14b --packs pack_a pack_b \
    --min-rank 121 --max-examples 180 --n-null 10 --max-valid-per-cell 60 --tag fig2eheldout

run "$OUT/fig2eheldout_gemma2_it_9b_summary.json" \
  "$PY" phase2_finer_cut.py --workspace . --model-key gemma2_it_9b --packs pack_a \
    --min-rank 121 --max-examples 180 --n-null 10 --max-valid-per-cell 60 --tag fig2eheldout

echo "=== Figure 2 Panel E: held-out replication DONE $(date -u +%FT%TZ) ===" | tee -a "$PROG"
touch "$OUT/FIG2_PANELE_HELDOUT_DONE"
echo ""
echo "Outputs: $OUT/fig2eheldout_{qwen_instruct_7b,qwen_instruct_14b,gemma2_it_9b}_pack_*_cases.csv"
echo "Next: copy/sync $OUT/fig2eheldout_*_cases.csv back to the machine running fig2_reanalysis.py,"
echo "then run:  python fig2_panelE_merge.py --workspace .  (produces panelE_percase.csv + panelE_summary_stats.json)"
