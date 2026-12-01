#!/bin/bash
set -e
PY=${PYTHON:-python3}
# Residual site only (the comparable, norm-invariant cut object) — fast.
# Gemma2 all families:
$PY site_audit_panel.py --workspace . --model-key gemma2_it_9b --pack pack_a --sites block_input_residual --max-examples 40 --max-valid 20 --n-null 8 --tag siteres
# OLMo2-13B SOLVABLE families (decisive capability test):
$PY site_audit_panel.py --workspace . --model-key olmo2_it_13b --pack pack_a --families mode_pick route_pick --sites block_input_residual --max-examples 60 --max-valid 20 --n-null 8 --tag siteres
# OLMo2-13B ALL families (contrast — family-mix dilution):
$PY site_audit_panel.py --workspace . --model-key olmo2_it_13b --pack pack_a --sites block_input_residual --max-examples 40 --max-valid 20 --n-null 8 --tag siteres_allfam
echo "SITEAUDIT2_DONE"
