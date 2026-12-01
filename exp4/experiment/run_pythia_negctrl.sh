#!/usr/bin/env bash
# This project — Pythia NEGATIVE-CONTROL run (claim-4 de-risking vs Tigges et al. 2024).
#
# Purpose: run the IDENTICAL position-level min-cut + permutation-null protocol
# (phase2_finer_cut.py) on the Pythia family, which CLAUDE.md designates a
# non-law-bearing negative-control family and which is the exact family Tigges et al.
# (arXiv:2407.10827) used to report circuit *component count* GROWS with scale.
#
# We measure our DIFFERENT object — the width of the evidence->answer min-cut over
# token POSITIONS vs task accuracy — on the same family. Two outcomes both help:
#   (i) Pythia's position-cut narrows-with-accuracy / is flat  => the sign difference
#       vs Tigges is an OBJECT difference (node-count vs position-cut), NOT a
#       contradiction. Tension reversed into support.
#   (ii) Pythia is too weak to solve the task (low clean_acc, cut_found ~0) => it is an
#       underpowered cell, documented as such, and the law-bearing claim stands on the
#       7 capable families. (Per project guardrails, an underpowered negative on a
#       negative-control family does NOT kill claim 4.)
#
# Protocol is UNCHANGED from the primary cells (same dual restore>=0.8 AND ablate>=0.8
# qualification, same size-matched permutation null, same `half` layer). Only the model
# set differs. Base GPTNeoX models run the few-shot raw-text FINAL_LABEL= format directly.
set -euo pipefail

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${WS}/${PYTHON:-python3}"
TAG="pythia_negctrl"
PACKS="pack_a pack_b"
MAX_EX="${MAX_EX:-60}"
N_NULL="${N_NULL:-12}"
MAX_VALID="${MAX_VALID:-60}"

# Smallest -> largest so a hung large model still leaves a usable scaling gradient.
MODELS="${MODELS:-pythia_1_4b pythia_2_8b pythia_6_9b pythia_12b}"

echo "[pythia-negctrl] workspace=${WS}"
echo "[pythia-negctrl] models=${MODELS} packs=${PACKS} max_ex=${MAX_EX} n_null=${N_NULL}"

for MK in ${MODELS}; do
  echo "=== [$(date -u +%H:%M:%S)] ${MK} ==="
  "${PY}" "${WS}/phase2_finer_cut.py" \
    --workspace "${WS}" \
    --model-key "${MK}" \
    --packs ${PACKS} \
    --max-examples "${MAX_EX}" \
    --layer-label half \
    --n-null "${N_NULL}" \
    --max-valid-per-cell "${MAX_VALID}" \
    --tag "${TAG}" \
  2>&1 | tee "${WS}/custom_outputs/${TAG}_${MK}.log" || {
      echo "[pythia-negctrl] ${MK} FAILED (continuing; documented as a cell failure)";
  }
done

echo "[pythia-negctrl] done. Summaries: ${WS}/custom_outputs/${TAG}_*_summary.json"
echo "[pythia-negctrl] now run: ${PY} ${WS}/summarize_pythia_negctrl.py"
