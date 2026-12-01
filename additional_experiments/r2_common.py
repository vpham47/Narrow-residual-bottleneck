"""Shared setup for the mean-ablation and changed-position-null experiments.

Reuses the shared helpers in r1_common.py and, through them, the
paper's own primitives (experiment/custom_experiment.py, phase2_finer_cut.py, ext4b, ext5).
Nothing here changes any definition used in the paper.

Paths (override with env vars if needed):
  EXP_DIR  -> the paper's experiment/ directory
  R1_OUT   -> held-out-run outputs (READ ONLY here: exp1_<model>_<pack>.jsonl give the cuts)
  R2_OUT   -> where this sub-repo writes
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R1_DIR = HERE
os.environ.setdefault("R1_OUT", str(R1_DIR / "outputs"))
if str(R1_DIR) not in sys.path:
    sys.path.insert(0, str(R1_DIR))

import r1_common as rc  # noqa: E402

R1_OUT = rc.OUT_DIR
R2_OUT = Path(os.environ.get("R2_OUT", str(HERE / "outputs"))).resolve()

# The two values each family's selector can take (see custom_experiment.compute_target_label).
SELECTOR_VALUES = {
    "mode_pick": ("observation", "registry"),
    "route_pick": ("alpha", "beta"),
    "tool_mode_pick": ("tool", "registry"),
}


def ensure_out() -> Path:
    R2_OUT.mkdir(parents=True, exist_ok=True)
    return R2_OUT
