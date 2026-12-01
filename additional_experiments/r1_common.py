"""Shared helpers for the additional experiments.

Every experiment here REUSES the paper's own primitives (experiment/custom_experiment.py and
experiment/phase2_finer_cut.py) for prompts, patching, scoring and qualification, so numbers are
directly comparable with the submission. Nothing in this file changes those definitions.

Paths (override with env vars if the HPC layout differs):
  EXP_DIR   -> the paper's experiment/ directory (prompts.jsonl, custom_outputs/, *.py)
  EXP4_DIR  -> exp4/experiment (head-level writer-unit code)
  R1_OUT    -> where this sub-repo writes its outputs
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import zlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

HERE = Path(__file__).resolve().parent
EXP_DIR = Path(os.environ.get("EXP_DIR", str(HERE.parent / "experiment"))).resolve()
EXP4_DIR = Path(os.environ.get("EXP4_DIR", str(HERE.parent / "exp4" / "experiment"))).resolve()
OUT_DIR = Path(os.environ.get("R1_OUT", str(HERE / "outputs"))).resolve()

# Families with a binary selector. claim_verify is excluded: it never yields admissible cases
# on the primary cells (0 valid in the submission's case files) and its answer is a match label,
# so "the selected value" is not a single token.
SELECTOR_FAMILIES = ["mode_pick", "route_pick", "tool_mode_pick"]
SELECTOR_GROUP = {"mode_pick": "mode_code", "route_pick": "switch_code", "tool_mode_pick": "mode_code"}
BRANCHES = {
    "mode_pick": ("observation", "registry"),
    "route_pick": ("alpha_track", "beta_track"),
    "tool_mode_pick": ("tool_code", "registry"),
}


def use_main_experiment() -> None:
    """Put the paper's experiment/ dir first on sys.path (custom_experiment, phase2_finer_cut)."""
    if not EXP_DIR.exists():
        raise SystemExit(f"[r1] EXP_DIR not found: {EXP_DIR}  (set EXP_DIR=/path/to/experiment)")
    p = str(EXP_DIR)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)


def use_exp4() -> None:
    if not EXP4_DIR.exists():
        raise SystemExit(f"[r1] EXP4_DIR not found: {EXP4_DIR}  (set EXP4_DIR=/path/to/exp4/experiment)")
    p = str(EXP4_DIR)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)


def ensure_out() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUT_DIR


def stable_rng(key: str) -> random.Random:
    return random.Random(zlib.crc32(key.encode("utf-8")) & 0xFFFFFFFF)


# ----------------------------------------------------------------------------- task logic

def selected_branch(row: Mapping[str, Any], *, scrubbed_values: Mapping[str, str] | None = None) -> str:
    """Which branch group the selector picks (in the clean prompt unless scrubbed values given)."""
    fam = str(row["prompt_family"])
    sel = SELECTOR_GROUP[fam]
    val = str(scrubbed_values.get(sel, row[sel])) if scrubbed_values else str(row[sel])
    a, b = BRANCHES[fam]
    if fam == "mode_pick":
        return a if val == "observation" else b
    if fam == "route_pick":
        return a if val == "alpha" else b
    if fam == "tool_mode_pick":
        return a if val == "tool" else b
    raise ValueError(fam)


def scrubbed_view(row: Mapping[str, Any]) -> Dict[str, Any]:
    """The row as the scrubbed prompt presents it (relevant groups replaced)."""
    rel = json.loads(str(row["relevant_groups_json"]))
    sv = json.loads(str(row["scrub_values_json"]))
    out = dict(row)
    for g in rel:
        out[g] = sv[g]
    return out


def fresh_counterfactuals(ce, row: Mapping[str, Any], n: int, key: str) -> List[Dict[str, Any]]:
    """Draw `n` NEW counterfactuals of the same item, with the same construction as the paper's
    scrub (selector flipped exactly as in the original; both branch values replaced), but with
    independently drawn replacement values. None equals the selection counterfactual.

    Constraints (same invariants the paper's generator enforces):
      - each replaced value differs from its clean value,
      - the two branches stay distinct in the counterfactual (unambiguous answer),
      - the counterfactual answer differs from the clean answer.
    """
    fam = str(row["prompt_family"])
    rel = json.loads(str(row["relevant_groups_json"]))
    base = json.loads(str(row["scrub_values_json"]))
    sel = SELECTOR_GROUP[fam]
    a, b = BRANCHES[fam]
    rng = stable_rng(f"r1cf|{key}|{row['prompt_id']}")
    seen = {tuple(str(base[g]) for g in rel)}
    out: List[Dict[str, Any]] = []
    tries = 0
    while len(out) < n and tries < 500:
        tries += 1
        sv = dict(base)
        for g in rel:
            if g == sel:
                continue
            sv[g] = rng.choice([lab for lab in ce.LABELS if lab != str(row[g])])
        sv[sel] = base[sel]
        sig = tuple(str(sv[g]) for g in rel)
        if sig in seen:
            continue
        view = dict(row)
        for g in rel:
            view[g] = sv[g]
        if str(view[a]) == str(view[b]):
            continue
        y_cf = ce.compute_target_label(view)
        if y_cf == str(row["correct_label"]):
            continue
        seen.add(sig)
        r2 = dict(row)
        r2["scrub_values_json"] = json.dumps(sv, sort_keys=True)
        r2["_cf_answer"] = y_cf
        r2["_cf_index"] = len(out)
        out.append(r2)
    return out


def changed_positions(clean_enc, scrub_enc, groups: Iterable[str]) -> List[int]:
    pos = []
    for g in groups:
        for p in clean_enc.group_positions.get(g, []):
            if int(clean_enc.input_ids[0, p]) != int(scrub_enc.input_ids[0, p]):
                pos.append(int(p))
    return sorted(pos)


def logical_set(row: Mapping[str, Any], clean_enc, scrub_enc) -> List[int]:
    """Ground truth implied by the task's rule: the answer is determined jointly by the selector
    token and the value token of the branch it selects. These are the changed tokens of the
    selector line and of the selected branch's line. The search never sees this definition."""
    fam = str(row["prompt_family"])
    return changed_positions(clean_enc, scrub_enc, [SELECTOR_GROUP[fam], selected_branch(row)])


def segment_spans(tokenizer, segments: Sequence[Mapping[str, str]]) -> List[Tuple[str, int, int]]:
    """(segment_group, start, end) token spans using the same incremental tokenization as
    custom_experiment.encode_prompt, so positions line up exactly."""
    text = ""
    ids: List[int] = []
    spans: List[Tuple[str, int, int]] = []
    for i, seg in enumerate(segments):
        prev = len(ids)
        text += str(seg["text"])
        ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
        g = str(seg["group"])
        if g == "context":
            g = "context_tail" if i >= len(segments) - 2 else "context_head"
        spans.append((g, prev, len(ids)))
    return spans


def position_roles(row, tokenizer, clean_enc, scrub_enc) -> Dict[int, str]:
    """Role of every token position, for reading what a cut is made of."""
    import custom_experiment as ce  # noqa: imported after use_main_experiment()
    fam = str(row["prompt_family"])
    sel = SELECTOR_GROUP[fam]
    chosen = selected_branch(row)
    other = [g for g in BRANCHES[fam] if g != chosen][0]
    rel = set(json.loads(str(row["relevant_groups_json"])))
    roles: Dict[int, str] = {}
    spans = segment_spans(tokenizer, ce.render_segments(row, scrubbed=False))
    for g, s, e in spans:
        for p in range(s, e):
            changed = int(clean_enc.input_ids[0, p]) != int(scrub_enc.input_ids[0, p])
            if g == sel:
                r = "selector_changed" if changed else "selector_line_other"
            elif g == chosen:
                r = "selected_value_changed" if changed else "selected_line_other"
            elif g == other:
                r = "other_value_changed" if changed else "other_line_other"
            elif g in rel:
                r = "relevant_line_other"
            elif g in ce.GROUP_ORDER:
                r = "distractor_line"
            elif g == "question":
                r = "question"
            elif g == "context_tail":
                r = "answer_prompt"
            else:
                r = "preamble"
            roles[p] = r
    last = clean_enc.prompt_len - 1
    roles[last] = "final_position"
    return roles


# ----------------------------------------------------------------------------- stats

def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float, float]:
    if n <= 0:
        return (math.nan, math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def bootstrap_mean(xs: Sequence[float], n_boot: int = 2000, seed: int = 0) -> Tuple[float, float, float]:
    xs = [float(x) for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return (math.nan, math.nan, math.nan)
    rng = random.Random(seed)
    m = sum(xs) / len(xs)
    bs = []
    for _ in range(n_boot):
        s = [xs[rng.randrange(len(xs))] for _ in xs]
        bs.append(sum(s) / len(s))
    bs.sort()
    return (m, bs[int(0.025 * n_boot)], bs[int(0.975 * n_boot) - 1])


def jaccard(a: Iterable[int], b: Iterable[int]) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return math.nan
    return len(a & b) / len(a | b)


def chance_jaccard(pool_size: int, k1: int, k2: int, n: int = 4000, seed: int = 0) -> float:
    if pool_size <= 0 or k1 <= 0 or k2 <= 0 or k1 > pool_size or k2 > pool_size:
        return math.nan
    rng = random.Random(seed)
    pool = list(range(pool_size))
    tot = 0.0
    for _ in range(n):
        tot += jaccard(rng.sample(pool, k1), rng.sample(pool, k2))
    return tot / n


def jsonl_append(path: Path, rec: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=_json_default) + "\n")


def jsonl_read(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)
