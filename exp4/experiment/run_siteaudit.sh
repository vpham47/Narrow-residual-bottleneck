#!/bin/bash
set -e
PY=${PYTHON:-python3}
S="block_input_residual attention_input mlp_write_after_norm post_attention_write_after_norm"
# Qwen + Gemma: all families
$PY site_audit_panel.py --workspace . --model-key qwen_instruct_7b --pack pack_a --sites $S --max-examples 40 --max-valid 24 --n-null 8 --tag siteaudit
$PY site_audit_panel.py --workspace . --model-key gemma2_it_9b --pack pack_a --sites $S --max-examples 40 --max-valid 24 --n-null 8 --tag siteaudit
# OLMo2-13B restricted to SOLVABLE families (mode_pick, route_pick) — the decisive capability-vs-instrument test
$PY site_audit_panel.py --workspace . --model-key olmo2_it_13b --pack pack_a --families mode_pick route_pick --sites $S --max-examples 60 --max-valid 24 --n-null 8 --tag siteaudit
# OLMo2-13B ALL families (for contrast — shows the family-mix dilution)
$PY site_audit_panel.py --workspace . --model-key olmo2_it_13b --pack pack_a --sites $S --max-examples 40 --max-valid 24 --n-null 8 --tag siteaudit_allfam
echo "SITEAUDIT_DONE"
