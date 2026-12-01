#!/usr/bin/env bash
# E4: powered head-level dissociation replication on additional families.
# Reconstructed ext2_writer_unit_cut.py, validated to reproduce archived Qwen2.5-7B.
# Powered vs the archived probe: max-valid 40 (was 30), both packs, all 4 families in
# the draw pool, n-null 12 (was 8), and the DECISIVE fix max-cut 10 (was 6 -> Gemma hit
# the width cap, so a real but WIDE neck was mis-recorded as "not found"). top-k-pool 40
# matches the validated Qwen2.5-7B reproduction setting exactly (do NOT change: 40 is what
# reproduced the archived numbers). Sequential (single L40S). Idempotent: skips done cells.
set -u
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
TAG=ext2e4
FAMS="mode_pick route_pick tool_mode_pick claim_verify"

run_cell () {
  local key="$1"; local pack="$2"
  local out="custom_outputs/${TAG}_${key}_${pack}_summary.json"
  if [ -f "$out" ]; then echo "[skip] $out exists"; return; fi
  echo "[run ] $(date +%H:%M:%S) :: $key / $pack"
  $PY ext2_writer_unit_cut.py --workspace . --model-key "$key" --pack "$pack" \
      --families $FAMS --max-examples 60 --max-valid 40 \
      --n-null 12 --max-cut 10 --top-k-pool 40 --tag "$TAG"
}

for key in llama32_it_3b qwen3_8b gemma2_it_9b; do
  for pack in pack_a pack_b; do
    run_cell "$key" "$pack"
  done
done
echo "E4_POWERED_ALL_DONE"
