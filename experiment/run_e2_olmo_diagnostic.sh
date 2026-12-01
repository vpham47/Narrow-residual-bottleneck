#!/bin/bash
# This project -- E2 OLMo2 ladder, STEP 1: layer sanity check before committing to a full run.
#
# OLMo2-13B already works at --layer-label half in this repo (analysis/site_audit_results.md:
# narrowest cut of any family, 9x over null). OLMo2-7B has never been tested here. Given the
# Llama-3.1-8B lesson (an untested checkpoint silently had its neck in the wrong quarter of
# the network at "half", producing a backwards/uninterpretable result until diagnosed), check
# 7B on a small subsample BEFORE running the full ladder, rather than after.
#
# Restricted to mode_pick + route_pick (the families OLMo2 can actually solve under this
# prompt format -- see analysis/site_audit_results.md Finding 2).
#
# Usage: bash run_e2_olmo_diagnostic.sh
# Then read the printed cut_found_rate per layer fraction before running run_e2_olmo.sh.
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
echo "=== OLMo2-7B layerband sanity check START $(date -u +%FT%TZ) ==="
"$PY" layerband_cut.py --workspace . --model-key olmo2_it_7b --packs pack_a \
  --families mode_pick route_pick --max-examples 60 --max-valid-per-cell 15 \
  --tag olmo7b_layerband
echo "=== done ==="
echo ""
echo "Read the cut_found_rate at each layer fraction above. If 0.5 (half) has a healthy"
echo "cut_found_rate similar to or better than the other fractions, run run_e2_olmo.sh as-is."
echo "If 0.5 collapses to ~0 while some other fraction is healthy (like Llama-3.1-8B did),"
echo "override the layer: LAYER=quarter bash run_e2_olmo.sh  (or whichever fraction label fits)."
