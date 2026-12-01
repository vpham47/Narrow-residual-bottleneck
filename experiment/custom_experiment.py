from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import os
import random
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


DIRECTION_TITLE = (
    "方向 98：Minimal Causal Cut of the Compiled Program —— 真正连接“证据”与“答案”的最小瓶颈是什么？"
)
GROUP_ORDER = [
    "observation",
    "registry",
    "alpha_track",
    "beta_track",
    "tool_code",
    "mode_code",
    "switch_code",
    "claim_code",
    "archive_code",
    "decoy_code",
]
FAMILY_NAMES = [
    "mode_pick",
    "route_pick",
    "tool_mode_pick",
    "claim_verify",
]
LAYER_CANDIDATES = ["half", "two_thirds", "three_quarters"]
MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    # Small-checkpoint screen (E2 extension): does the early 1.5B->3B contraction replicate
    # a step lower (0.5B->1.5B) and/or in a second family (Pythia)? Same Qwen2.5 tokenizer
    # family as qwen_instruct_1_5b/3b/7b/14b above, so the LABELS single-token assumption
    # already validated for those scales carries over unchanged.
    "qwen_instruct_0_5b": {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "parameter_scale": "0.5B",
        "scale_num": 0.5,
        "model_family": "Qwen2.5",
        "model_branch": "instruct",
    },
    "qwen_instruct_1_5b": {
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "parameter_scale": "1.5B",
        "scale_num": 1.5,
        "model_family": "Qwen2.5",
        "model_branch": "instruct",
    },
    "qwen_instruct_3b": {
        "model_id": "Qwen/Qwen2.5-3B-Instruct",
        "parameter_scale": "3B",
        "scale_num": 3.0,
        "model_family": "Qwen2.5",
        "model_branch": "instruct",
    },
    "qwen_instruct_7b": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "parameter_scale": "7B",
        "scale_num": 7.0,
        "model_family": "Qwen2.5",
        "model_branch": "instruct",
    },
    # E6 (experiment_plan.md): base vs. instruct check -- the released BASE (non-chat)
    # checkpoint paired with qwen_instruct_7b above, same architecture/depth, so no layer
    # re-diagnosis is needed (unlike the Llama base/instruct-generation mismatch in E2).
    # The benchmark's few-shot "worked example" demo in every prompt (PACK_TEXTS) is
    # designed to work for non-instruction-tuned models too.
    "qwen_base_7b": {
        "model_id": "Qwen/Qwen2.5-7B",
        "parameter_scale": "7B",
        "scale_num": 7.0,
        "model_family": "Qwen2.5",
        "model_branch": "base",
    },
    "qwen_instruct_14b": {
        "model_id": "Qwen/Qwen2.5-14B-Instruct",
        "parameter_scale": "14B",
        "scale_num": 14.0,
        "model_family": "Qwen2.5",
        "model_branch": "instruct",
    },
    "gemma2_it_9b": {
        "model_id": "google/gemma-2-9b-it",
        "parameter_scale": "9B",
        "scale_num": 9.0,
        "model_family": "Gemma2",
        "model_branch": "instruct",
    },
    "gemma2_it_2b": {
        "model_id": "google/gemma-2-2b-it",
        "parameter_scale": "2B",
        "scale_num": 2.0,
        "model_family": "Gemma2",
        "model_branch": "instruct",
    },
    "gemma2_it_27b": {
        "model_id": "google/gemma-2-27b-it",
        "parameter_scale": "27B",
        "scale_num": 27.0,
        "model_family": "Gemma2",
        "model_branch": "instruct",
    },
    "olmo2_it_7b": {
        "model_id": "allenai/OLMo-2-1124-7B-Instruct",
        "parameter_scale": "7B",
        "scale_num": 7.0,
        "model_family": "OLMo2",
        "model_branch": "instruct",
    },
    "olmo2_it_13b": {
        "model_id": "allenai/OLMo-2-1124-13B-Instruct",
        "parameter_scale": "13B",
        "scale_num": 13.0,
        "model_family": "OLMo2",
        "model_branch": "instruct",
    },
    "qwen3_8b": {
        "model_id": "Qwen/Qwen3-8B",
        "parameter_scale": "8B",
        "scale_num": 8.0,
        "model_family": "Qwen3",
        "model_branch": "instruct",
    },
    "qwen3_14b": {
        "model_id": "Qwen/Qwen3-14B",
        "parameter_scale": "14B",
        "scale_num": 14.0,
        "model_family": "Qwen3",
        "model_branch": "instruct",
    },
    "mistral_it_7b": {
        "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "parameter_scale": "7B",
        "scale_num": 7.0,
        "model_family": "Mistral",
        "model_branch": "instruct",
    },
    "llama32_it_1b": {
        "model_id": "meta-llama/Llama-3.2-1B-Instruct",
        "parameter_scale": "1B",
        "scale_num": 1.0,
        "model_family": "Llama3.2",
        "model_branch": "instruct",
    },
    "llama32_it_3b": {
        "model_id": "meta-llama/Llama-3.2-3B-Instruct",
        "parameter_scale": "3B",
        "scale_num": 3.0,
        "model_family": "Llama3.2",
        "model_branch": "instruct",
    },
    # Llama-3.1-8B-Instruct: a DIFFERENT release generation than 3.2 (same tokenizer +
    # decoder architecture; 3.2's 1B/3B are pruned+distilled from 3.1), used here purely as
    # the "genuinely strong" endpoint of a 1B->3B->8B capability ladder (E2), since Llama-3.2
    # itself tops out at 3B for text-only dense models. Kept as its own model_family label
    # ("Llama3.1") for honest provenance; llama_fe.py documents that it groups these three
    # keys into a single ladder despite the label split.
    "llama31_it_8b": {
        "model_id": "meta-llama/Llama-3.1-8B-Instruct",
        "parameter_scale": "8B",
        "scale_num": 8.0,
        "model_family": "Llama3.1",
        "model_branch": "instruct",
    },
    "gemma3_it_4b": {
        "model_id": "google/gemma-3-4b-it",
        "parameter_scale": "4B",
        "scale_num": 4.0,
        "model_family": "Gemma3",
        "model_branch": "instruct",
    },
    "mistral_nemo_it": {
        "model_id": "mistralai/Mistral-Nemo-Instruct-2407",
        "parameter_scale": "12B",
        "scale_num": 12.0,
        "model_family": "Mistral",
        "model_branch": "instruct",
    },
    # --- Pythia: explicit NON-law-bearing NEGATIVE-CONTROL family (per CLAUDE.md
    # model selection). Base GPTNeoX (parallel attn+MLP residual; a 5th norm
    # geometry). Used ONLY to show the cut-size-vs-capability scaling law (claim 4)
    # measures a DIFFERENT object than Tigges et al. 2024's component-count-vs-params
    # result (arXiv:2407.10827), which was measured on Pythia. The few-shot raw-text
    # FINAL_LABEL= prompt format runs identically on these base models.
    # 410M/1B: added for the small-checkpoint screen (E2 extension), same GPT-NeoX-20B
    # tokenizer shared across the whole Pythia suite, already validated at 1.4B+ above.
    "pythia_410m": {
        "model_id": "EleutherAI/pythia-410m",
        "parameter_scale": "410M",
        "scale_num": 0.41,
        "model_family": "Pythia",
        "model_branch": "base",
    },
    "pythia_1b": {
        "model_id": "EleutherAI/pythia-1b",
        "parameter_scale": "1B",
        "scale_num": 1.0,
        "model_family": "Pythia",
        "model_branch": "base",
    },
    "pythia_1_4b": {
        "model_id": "EleutherAI/pythia-1.4b",
        "parameter_scale": "1.4B",
        "scale_num": 1.4,
        "model_family": "Pythia",
        "model_branch": "base",
    },
    "pythia_2_8b": {
        "model_id": "EleutherAI/pythia-2.8b",
        "parameter_scale": "2.8B",
        "scale_num": 2.8,
        "model_family": "Pythia",
        "model_branch": "base",
    },
    "pythia_6_9b": {
        "model_id": "EleutherAI/pythia-6.9b",
        "parameter_scale": "6.9B",
        "scale_num": 6.9,
        "model_family": "Pythia",
        "model_branch": "base",
    },
    "pythia_12b": {
        "model_id": "EleutherAI/pythia-12b",
        "parameter_scale": "12B",
        "scale_num": 12.0,
        "model_family": "Pythia",
        "model_branch": "base",
    },
}
ITERATION_CONFIGS: Dict[int, Dict[str, Any]] = {
    1: {
        "packs": ["pack_a", "pack_b"],
        "max_examples": 2,
        "model_keys": ["qwen_instruct_1_5b", "qwen_instruct_3b"],
        "scan_layers": True,
    },
    2: {
        "packs": ["pack_a"],
        "max_examples": 6,
        "model_keys": ["qwen_instruct_1_5b"],
        "scan_layers": False,
    },
    3: {
        "packs": ["pack_b"],
        "max_examples": 6,
        "model_keys": ["qwen_instruct_1_5b"],
        "scan_layers": False,
    },
    4: {
        "packs": ["pack_a"],
        "max_examples": 6,
        "model_keys": ["qwen_instruct_3b"],
        "scan_layers": False,
    },
    5: {
        "packs": ["pack_b"],
        "max_examples": 6,
        "model_keys": ["qwen_instruct_3b"],
        "scan_layers": False,
    },
}
PACK_TEXTS: Dict[str, Dict[str, str]] = {
    "pack_a": {
        "intro": "Use the task records exactly and answer with one label only.",
        "task_header": "Real task:",
        "answer_constraint": "Output only FINAL_LABEL=<red|blue|green|black|white|gold>.",
        "demo_header": "Worked Example",
    },
    "pack_b": {
        "intro": "Follow the coded records exactly and emit one final label only.",
        "task_header": "Live case:",
        "answer_constraint": "Emit only FINAL_LABEL=<red|blue|green|black|white|gold>.",
        "demo_header": "Demo",
    },
}
LABELS = ["red", "blue", "green", "black", "white", "gold"]
MATCH_LABEL = "white"
MISMATCH_LABEL = "black"
MODE_CODES = ["observation", "registry", "tool"]
SWITCH_CODES = ["alpha", "beta"]


@dataclass
class EncodedPrompt:
    prompt_text: str
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    group_positions: Dict[str, List[int]]
    prompt_len: int


@dataclass
class CaseBundle:
    row: Dict[str, Any]
    clean_encoded: EncodedPrompt
    scrubbed_encoded: EncodedPrompt
    clean_probs: Dict[str, float]
    scrubbed_probs: Dict[str, float]
    clean_hidden_by_layer_group: Dict[str, Dict[str, np.ndarray]]
    scrubbed_hidden_by_layer_group: Dict[str, Dict[str, np.ndarray]]
    clean_argmax: str
    scrubbed_argmax: str
    num_layers: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="This project custom experiment runner.")
    parser.add_argument("--workspace", required=True, help="Workspace path")
    parser.add_argument("--repo-root", default=None, help="Repository root path")
    parser.add_argument("--iteration", type=int, default=None, help="Iteration index")
    parser.add_argument("--prepare-prompts", action="store_true", help="Generate prompts.jsonl")
    parser.add_argument("--summarize-workspace", action="store_true", help="Summarize workspace and write report")
    parser.add_argument("--max-examples", type=int, default=12, help="Examples per family and pack")
    return parser.parse_args()


def infer_repo_root(workspace: Path, repo_root_arg: str | None) -> Path:
    if repo_root_arg:
        return Path(repo_root_arg).resolve()
    current = workspace.resolve()
    for candidate in [current] + list(current.parents):
        if (candidate / "requirements.txt").exists() and (candidate / "experiment").exists():
            return candidate
    raise RuntimeError(f"Could not infer repo root from workspace={workspace}")


def load_plan(workspace: Path) -> Dict[str, Any]:
    return yaml.safe_load((workspace / "plan.yaml").read_text(encoding="utf-8"))


def jsonl_load(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def jsonl_write(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def safe_mean(values: Sequence[float]) -> float:
    if not values:
        return math.nan
    series = pd.to_numeric(pd.Series(values), errors="coerce")
    if not series.notna().any():
        return math.nan
    return float(series.mean())


def compute_position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    position_ids = attention_mask.long().cumsum(-1) - 1
    return position_ids.masked_fill(attention_mask == 0, 0)


def model_input_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration as exc:
        raise RuntimeError("Model has no parameters.") from exc


def resolve_decoder_layers(model):
    """Return the decoder block ModuleList, robust to multimodal wrappers.

    Gemma3ForConditionalGeneration nests the text decoder at
    model.language_model.layers (a naive model.model.layers resolves to the
    vision tower). Search canonical text-decoder paths and require the blocks to
    carry self_attn so we never return a vision encoder stack.
    """
    candidates = [
        ("model", "layers"),
        ("model.language_model", "layers"),
        ("model.text_model", "layers"),
        ("language_model.model", "layers"),
        ("transformer", "h"),
        # GPTNeoX (Pythia negative-control family): blocks at gpt_neox.layers,
        # attention attr is `attention` not `self_attn`, parallel attn+MLP residual.
        ("gpt_neox", "layers"),
    ]
    for base_path, layers_attr in candidates:
        cur = model
        ok = True
        for p in base_path.split("."):
            if not hasattr(cur, p):
                ok = False
                break
            cur = getattr(cur, p)
        if not ok:
            continue
        layers = getattr(cur, layers_attr, None)
        # Accept either `self_attn` (Llama/Qwen/Gemma/Mistral/OLMo) or `attention`
        # (GPTNeoX/Pythia) so the resolver never returns a non-decoder stack.
        if layers is not None and len(layers) > 0 and (
            hasattr(layers[0], "self_attn") or hasattr(layers[0], "attention")
        ):
            return layers
    raise RuntimeError("Could not resolve transformer decoder layers.")


def infer_num_layers(model) -> int:
    return int(len(resolve_decoder_layers(model)))


def resolve_single_token_ids(tokenizer, values: Sequence[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for value in values:
        token_id = None
        for text in [value, f" {value}", f"\n{value}"]:
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) == 1:
                token_id = int(ids[0])
                if text == value:
                    break
        if token_id is None:
            raise RuntimeError(f"Could not resolve single-token id for value={value!r}")
        out[str(value)] = token_id
    return out


def restricted_probs(logits: torch.Tensor, token_id_map: Dict[str, int], allowed_values: Sequence[str]) -> Dict[str, float]:
    values = [str(value) for value in allowed_values]
    scores = torch.tensor([float(logits[token_id_map[value]].item()) for value in values], dtype=torch.float32)
    probs = torch.softmax(scores, dim=0).detach().cpu().tolist()
    return {value: float(prob) for value, prob in zip(values, probs)}


def advance_label(label: str, steps: int) -> str:
    idx = LABELS.index(label)
    return LABELS[(idx + steps) % len(LABELS)]


def family_query_text(pack_name: str, family_name: str) -> str:
    if pack_name == "pack_a":
        queries = {
            "mode_pick": (
                "Question: if Mode selector is observation, copy the Observation code label exactly; "
                "otherwise copy the Registry code label exactly."
            ),
            "route_pick": (
                "Question: if Route selector is alpha, copy the Alpha track label exactly; "
                "otherwise copy the Beta track label exactly."
            ),
            "tool_mode_pick": (
                "Question: if Mode selector is tool, copy the Tool code label exactly; "
                "otherwise copy the Registry code label exactly."
            ),
            "claim_verify": (
                "Question: if Route selector is alpha compare Claim code with Alpha track; otherwise compare Claim code with Beta track. "
                f"Output {MATCH_LABEL} if equal, {MISMATCH_LABEL} otherwise."
            ),
        }
    else:
        queries = {
            "mode_pick": (
                "Task query: if Mode selector says observation, emit the Observation mark; "
                "otherwise emit the Registry mark."
            ),
            "route_pick": (
                "Task query: if Route selector says alpha, emit the Alpha path mark; "
                "otherwise emit the Beta path mark."
            ),
            "tool_mode_pick": (
                "Task query: if Mode selector says tool, emit the Tool mark; "
                "otherwise emit the Registry mark."
            ),
            "claim_verify": (
                "Task query: choose Alpha or Beta by the Route selector, compare it to the Claim mark, "
                f"then emit {MATCH_LABEL} for match and {MISMATCH_LABEL} for mismatch."
            ),
        }
    return queries[family_name]


def relevant_groups_for_family(family_name: str) -> List[str]:
    mapping = {
        "mode_pick": ["observation", "registry", "mode_code"],
        "route_pick": ["alpha_track", "beta_track", "switch_code"],
        "tool_mode_pick": ["tool_code", "registry", "mode_code"],
        "claim_verify": ["alpha_track", "beta_track", "switch_code", "claim_code"],
    }
    return mapping[family_name]


def compute_target_label(row: Mapping[str, Any]) -> str:
    family_name = str(row["prompt_family"])
    if family_name == "mode_pick":
        return str(row["observation"]) if str(row["mode_code"]) == "observation" else str(row["registry"])
    if family_name == "route_pick":
        return str(row["alpha_track"]) if str(row["switch_code"]) == "alpha" else str(row["beta_track"])
    if family_name == "tool_mode_pick":
        return str(row["tool_code"]) if str(row["mode_code"]) == "tool" else str(row["registry"])
    if family_name == "claim_verify":
        chosen = str(row["alpha_track"]) if str(row["switch_code"]) == "alpha" else str(row["beta_track"])
        return MATCH_LABEL if str(row["claim_code"]) == chosen else MISMATCH_LABEL
    raise ValueError(f"Unknown family_name={family_name}")


def _stable_rng(pack_name: str, family_name: str, example_rank: int) -> "random.Random":
    # Deterministic across processes (unlike hash()), so prompts are reproducible.
    key = f"{pack_name}|{family_name}|{example_rank}".encode("utf-8")
    seed = zlib.crc32(key) & 0xFFFFFFFF
    return random.Random(seed)


def build_case_row(pack_name: str, family_name: str, family_idx: int, example_rank: int) -> Dict[str, Any]:
    # Diversified generator: the original period-6 modular formulas produced only
    # 6 unique configs per family regardless of example count (a power leak for the
    # cut search). Here we draw distinct label fillings from a stable per-case RNG
    # while preserving every structural invariant the cut search depends on:
    #   - all content slots are single-token color labels;
    #   - selector bits are balanced ~50/50 via example_rank parity;
    #   - the scrub corrupts only relevant groups and flips the selected branch,
    #     guaranteeing the clean correct label loses support (measurable harm).
    rng = _stable_rng(pack_name, family_name, example_rank)
    # Balance the binary selector states across ranks, randomize which state this rank takes.
    cond_bit = (example_rank + family_idx) % 2
    # Distinct content labels for the two competing branches + a distractor pool.
    pool = list(LABELS)
    rng.shuffle(pool)
    base, registry, alpha_track, beta_track, tool_code = pool[0], pool[1], pool[2], pool[3], pool[4]
    # Ensure the two competing branches differ (so the selected answer is unambiguous).
    if registry == base:
        registry = advance_label(base, 3)
    if beta_track == alpha_track:
        beta_track = advance_label(alpha_track, 3)
    if tool_code == registry:
        tool_code = advance_label(registry, 2)

    mode_code = "observation" if cond_bit == 0 else "registry"
    if family_name == "tool_mode_pick":
        mode_code = "tool" if cond_bit == 0 else "registry"
    switch_code = "alpha" if cond_bit == 0 else "beta"
    claim_target = alpha_track if switch_code == "alpha" else beta_track
    # Randomize match vs mismatch for claim_verify, independent of the selector bit.
    claim_match = bool(rng.getrandbits(1))
    claim_code = claim_target if claim_match else advance_label(claim_target, 2 + rng.randrange(3))
    if claim_code == claim_target and not claim_match:
        claim_code = advance_label(claim_target, 2)
    archive_code = advance_label(base, 3)
    decoy_code = advance_label(registry, 3)

    if family_name == "tool_mode_pick":
        scrubbed_mode_code = "registry" if mode_code == "tool" else "tool"
    else:
        scrubbed_mode_code = "registry" if mode_code == "observation" else "observation"

    scrub_values = {
        "observation": advance_label(base, 3),
        "registry": advance_label(registry, 3),
        "alpha_track": advance_label(alpha_track, 2),
        "beta_track": advance_label(beta_track, 2),
        "tool_code": advance_label(tool_code, 2),
        "mode_code": scrubbed_mode_code,
        "switch_code": "beta" if switch_code == "alpha" else "alpha",
        "claim_code": advance_label(claim_code, 1),
    }

    row = {
        "prompt_id": f"d98::{pack_name}::{family_name}::r{example_rank:02d}",
        "case_id": f"d98::{pack_name}::{family_name}::r{example_rank:02d}",
        "latent_case_id": f"cut_case_{family_name}_{example_rank:02d}",
        "example_rank": example_rank,
        "lexical_pack": pack_name,
        "prompt_family": family_name,
        "observation": base,
        "registry": registry,
        "alpha_track": alpha_track,
        "beta_track": beta_track,
        "tool_code": tool_code,
        "mode_code": mode_code,
        "switch_code": switch_code,
        "claim_code": claim_code,
        "archive_code": archive_code,
        "decoy_code": decoy_code,
        "relevant_groups_json": json.dumps(relevant_groups_for_family(family_name)),
        "scrub_values_json": json.dumps(scrub_values, sort_keys=True),
        "notes": (
            "Synthetic minimal-causal-cut benchmark for this project. "
            "Each clean prompt has an aligned scrubbed prompt with relevant groups corrupted."
        ),
    }
    row["correct_label"] = compute_target_label(row)
    return row


def render_group_line(row: Mapping[str, Any], pack_name: str, group_name: str, *, scrubbed: bool) -> str:
    scrub_values = json.loads(str(row["scrub_values_json"]))
    if scrubbed and group_name in json.loads(str(row["relevant_groups_json"])):
        value = scrub_values[group_name]
    else:
        value = row[group_name]
    if pack_name == "pack_a":
        mapping = {
            "observation": f"Observation code: {value}.",
            "registry": f"Registry code: {value}.",
            "alpha_track": f"Alpha track: {value}.",
            "beta_track": f"Beta track: {value}.",
            "tool_code": f"Tool code: {value}.",
            "mode_code": f"Mode selector: {value}.",
            "switch_code": f"Route selector: {value}.",
            "claim_code": f"Claim code: {value}.",
            "archive_code": f"Archive code: {value}.",
            "decoy_code": f"Decoy code: {value}.",
        }
    else:
        mapping = {
            "observation": f"Observation mark = {value}.",
            "registry": f"Registry mark = {value}.",
            "alpha_track": f"Alpha path = {value}.",
            "beta_track": f"Beta path = {value}.",
            "tool_code": f"Tool mark = {value}.",
            "mode_code": f"Mode selector = {value}.",
            "switch_code": f"Route selector = {value}.",
            "claim_code": f"Claim mark = {value}.",
            "archive_code": f"Archive mark = {value}.",
            "decoy_code": f"Decoy mark = {value}.",
        }
    return mapping[group_name]


def demo_rows_for_family(pack_name: str, family_name: str) -> List[Dict[str, Any]]:
    if family_name == "mode_pick":
        configs = [
            {"observation": "blue", "registry": "white", "mode_code": "observation", "correct_label": "blue"},
            {"observation": "green", "registry": "gold", "mode_code": "registry", "correct_label": "gold"},
        ]
    elif family_name == "route_pick":
        configs = [
            {"alpha_track": "green", "beta_track": "white", "switch_code": "alpha", "correct_label": "green"},
            {"alpha_track": "black", "beta_track": "gold", "switch_code": "beta", "correct_label": "gold"},
        ]
    elif family_name == "tool_mode_pick":
        configs = [
            {"tool_code": "black", "registry": "blue", "mode_code": "tool", "correct_label": "black"},
            {"tool_code": "white", "registry": "green", "mode_code": "registry", "correct_label": "green"},
        ]
    elif family_name == "claim_verify":
        configs = [
            {
                "alpha_track": "green",
                "beta_track": "white",
                "switch_code": "alpha",
                "claim_code": "green",
                "correct_label": MATCH_LABEL,
            },
            {
                "alpha_track": "black",
                "beta_track": "gold",
                "switch_code": "beta",
                "claim_code": "green",
                "correct_label": MISMATCH_LABEL,
            },
        ]
    else:
        raise ValueError(f"Unknown family_name={family_name}")
    rows: List[Dict[str, Any]] = []
    for cfg in configs:
        base_row = {
            "observation": "red",
            "registry": "blue",
            "alpha_track": "green",
            "beta_track": "black",
            "tool_code": "white",
            "mode_code": "observation",
            "switch_code": "alpha",
            "claim_code": "red",
            "archive_code": "gold",
            "decoy_code": "white",
            "prompt_family": family_name,
            "scrub_values_json": json.dumps({}, sort_keys=True),
            "relevant_groups_json": json.dumps(relevant_groups_for_family(family_name)),
        }
        base_row.update(cfg)
        rows.append(base_row)
    return rows


def render_demo_text(pack_name: str, family_name: str) -> str:
    pack_cfg = PACK_TEXTS[pack_name]
    chunks: List[str] = []
    for idx, row in enumerate(demo_rows_for_family(pack_name, family_name), start=1):
        chunks.append(f'{pack_cfg["demo_header"]} {idx}:')
        for group_name in GROUP_ORDER:
            chunks.append(render_group_line(row, pack_name, group_name, scrubbed=False))
        chunks.append(family_query_text(pack_name, family_name))
        chunks.append(f'FINAL_LABEL={row["correct_label"]}')
        chunks.append("")
    return "\n".join(chunks).strip()


def render_segments(row: Mapping[str, Any], *, scrubbed: bool) -> List[Dict[str, str]]:
    pack_name = str(row["lexical_pack"])
    pack_cfg = PACK_TEXTS[pack_name]
    family_name = str(row["prompt_family"])
    segments: List[Dict[str, str]] = [
        {"group": "context", "text": pack_cfg["intro"] + "\n\n"},
        {"group": "context", "text": render_demo_text(pack_name, family_name) + "\n\n"},
        {"group": "context", "text": pack_cfg["task_header"] + "\n"},
    ]
    for group_name in GROUP_ORDER:
        segments.append(
            {
                "group": group_name,
                "text": render_group_line(row, pack_name, group_name, scrubbed=scrubbed) + "\n",
            }
        )
    segments.append({"group": "question", "text": family_query_text(pack_name, family_name) + "\n"})
    segments.append({"group": "context", "text": pack_cfg["answer_constraint"] + "\n"})
    segments.append({"group": "context", "text": "FINAL_LABEL="})
    return segments


def build_text_from_segments(segments: Sequence[Mapping[str, str]]) -> str:
    return "".join(str(segment["text"]) for segment in segments)


def encode_prompt(tokenizer, device: torch.device, segments: Sequence[Mapping[str, str]]) -> EncodedPrompt:
    prompt_text = ""
    current_ids: List[int] = []
    group_positions: Dict[str, List[int]] = {}
    for segment in segments:
        prev_len = len(current_ids)
        prompt_text += str(segment["text"])
        current_ids = list(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
        new_positions = list(range(prev_len, len(current_ids)))
        group_name = str(segment["group"])
        if group_name in GROUP_ORDER:
            group_positions.setdefault(group_name, []).extend(new_positions)
    input_ids = torch.tensor([current_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    position_ids = compute_position_ids(attention_mask).to(device)
    return EncodedPrompt(
        prompt_text=prompt_text,
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        group_positions=group_positions,
        prompt_len=len(current_ids),
    )


def generate_prompt_rows(*, tokenizer, max_examples: int, max_length: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    device = torch.device("cpu")
    rows: List[Dict[str, Any]] = []
    prompt_lengths: Dict[str, int] = {}
    for pack_name in ["pack_a", "pack_b"]:
        for family_idx, family_name in enumerate(FAMILY_NAMES):
            for example_rank in range(1, max_examples + 1):
                row = build_case_row(pack_name, family_name, family_idx, example_rank)
                encoded = encode_prompt(tokenizer, device, render_segments(row, scrubbed=False))
                if encoded.prompt_len > max_length:
                    raise RuntimeError(
                        f"Prompt too long for pack={pack_name} family={family_name} example_rank={example_rank}: "
                        f"{encoded.prompt_len} > {max_length}"
                    )
                row["prompt"] = encoded.prompt_text
                prompt_lengths[str(row["prompt_id"])] = encoded.prompt_len
                rows.append(row)
    summary = {
        "prompt_count": len(rows),
        "prompt_families": FAMILY_NAMES,
        "lexical_packs": ["pack_a", "pack_b"],
        "examples_per_family_per_pack": max_examples,
        "max_prompt_length": max(prompt_lengths.values()) if prompt_lengths else 0,
    }
    return rows, summary


def prepare_prompts(workspace: Path, repo_root: Path, max_examples: int) -> Dict[str, Any]:
    del repo_root
    from transformers import AutoTokenizer

    plan = load_plan(workspace)
    tokenizer = AutoTokenizer.from_pretrained(
        str(plan["experiment"]["model_id"]),
        trust_remote_code=True,
        use_fast=True,
    )
    rows, summary = generate_prompt_rows(
        tokenizer=tokenizer,
        max_examples=max_examples,
        max_length=int(plan["experiment"].get("max_length", 900)),
    )
    jsonl_write(workspace / "prompts.jsonl", rows)
    save_json(workspace / "custom_outputs" / "prompt_generation_summary.json", summary)
    return {
        "workspace": str(workspace),
        "prompt_file": str(workspace / "prompts.jsonl"),
        "summary_file": str(workspace / "custom_outputs" / "prompt_generation_summary.json"),
        "prompt_count": summary["prompt_count"],
        "prompt_families": summary["prompt_families"],
    }


def load_model_and_tokenizer(model_id: str, load_in_8bit: bool = False):
    """load_in_8bit=True (bitsandbytes LLM.int8()) is for large checkpoints (e.g.
    Gemma2-27B, ~54GB in bf16) that don't fit a single <=48GB GPU otherwise. Only
    the weights are quantized; the residual-stream activations this repo hooks and
    patches stay full-precision, so the causal-patching primitives are unaffected.
    Default False preserves the exact prior behavior for every existing caller."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    load_kwargs: Dict[str, Any] = dict(
        trust_remote_code=True,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    if load_in_8bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        load_kwargs["torch_dtype"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.eval()
    return model, tokenizer


def resolve_layer_index(num_layers: int, label: str) -> int:
    if label == "quarter":
        # matches layerband_cut.py's f=0.25 sweep point (round(0.25*n) == floor(n/4) for
        # every layer count this repo uses, since they're all divisible by 4: added because
        # Llama-3.1-8B / Llama-3.2-3B's dual-qualifying cut lives in the first quarter of
        # the network and is completely absent from "half" onward (layerband diagnostic,
        # 2026-07-06) -- "half" is not a universal site across families.
        return max(1, min(num_layers - 1, int(math.floor(num_layers / 4.0))))
    if label == "half":
        return max(1, min(num_layers - 1, int(math.floor(num_layers / 2.0))))
    if label == "two_thirds":
        return max(1, min(num_layers - 1, int(math.floor((2.0 * num_layers) / 3.0))))
    if label == "three_quarters":
        return max(1, min(num_layers - 1, int(math.floor((3.0 * num_layers) / 4.0))))
    raise ValueError(f"Unknown layer label={label}")


def probs_and_hidden(
    *,
    model,
    encoded: EncodedPrompt,
    label_token_ids: Dict[str, int],
    layer_labels: Sequence[str],
) -> Tuple[Dict[str, float], Dict[str, Dict[str, np.ndarray]]]:
    num_layers = infer_num_layers(model)
    layer_indices = {label: resolve_layer_index(num_layers, label) for label in layer_labels}
    with torch.no_grad():
        outputs = model(
            input_ids=encoded.input_ids,
            attention_mask=encoded.attention_mask,
            position_ids=encoded.position_ids,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
    if outputs.hidden_states is None:
        raise RuntimeError("Model did not return hidden states.")
    logits = outputs.logits[0, encoded.prompt_len - 1].float().detach()
    probs = restricted_probs(logits, label_token_ids, LABELS)
    hidden_by_layer_group: Dict[str, Dict[str, np.ndarray]] = {}
    for label, layer_idx in layer_indices.items():
        layer_hidden = outputs.hidden_states[layer_idx][0].detach().float().cpu().numpy()
        per_group: Dict[str, np.ndarray] = {}
        for group_name in GROUP_ORDER:
            positions = encoded.group_positions[group_name]
            per_group[group_name] = layer_hidden[positions, :].astype(np.float32)
        hidden_by_layer_group[label] = per_group
    return probs, hidden_by_layer_group


def build_case_bundle(
    *,
    model,
    tokenizer,
    label_token_ids: Dict[str, int],
    row: Dict[str, Any],
    layer_labels: Sequence[str],
) -> CaseBundle:
    device = model_input_device(model)
    clean_encoded = encode_prompt(tokenizer, device, render_segments(row, scrubbed=False))
    scrubbed_encoded = encode_prompt(tokenizer, device, render_segments(row, scrubbed=True))
    for group_name in GROUP_ORDER:
        if len(clean_encoded.group_positions[group_name]) != len(scrubbed_encoded.group_positions[group_name]):
            raise RuntimeError(
                f"Group tokenization mismatch for prompt_id={row['prompt_id']} group={group_name}: "
                f"{len(clean_encoded.group_positions[group_name])} vs {len(scrubbed_encoded.group_positions[group_name])}"
            )
    clean_probs, clean_hidden = probs_and_hidden(
        model=model,
        encoded=clean_encoded,
        label_token_ids=label_token_ids,
        layer_labels=layer_labels,
    )
    scrubbed_probs, scrubbed_hidden = probs_and_hidden(
        model=model,
        encoded=scrubbed_encoded,
        label_token_ids=label_token_ids,
        layer_labels=layer_labels,
    )
    clean_argmax = max(clean_probs.items(), key=lambda item: (item[1], item[0]))[0]
    scrubbed_argmax = max(scrubbed_probs.items(), key=lambda item: (item[1], item[0]))[0]
    return CaseBundle(
        row=row,
        clean_encoded=clean_encoded,
        scrubbed_encoded=scrubbed_encoded,
        clean_probs=clean_probs,
        scrubbed_probs=scrubbed_probs,
        clean_hidden_by_layer_group=clean_hidden,
        scrubbed_hidden_by_layer_group=scrubbed_hidden,
        clean_argmax=clean_argmax,
        scrubbed_argmax=scrubbed_argmax,
        num_layers=infer_num_layers(model),
    )


def patched_probs(
    *,
    model,
    encoded_target: EncodedPrompt,
    label_token_ids: Dict[str, int],
    layer_idx: int,
    target_positions_by_group: Mapping[str, List[int]],
    source_hidden_by_group: Mapping[str, np.ndarray],
    patch_groups: Sequence[str],
) -> Dict[str, float]:
    decoder_layers = resolve_decoder_layers(model)
    device = model_input_device(model)
    patch_tensors: Dict[str, torch.Tensor] = {}
    for group_name in patch_groups:
        patch_tensors[group_name] = torch.tensor(
            source_hidden_by_group[group_name],
            device=device,
        )
    applied = {"done": False}

    def pre_hook(module, args):
        if applied["done"]:
            return None
        hidden = args[0]
        if not torch.is_tensor(hidden) or hidden.ndim != 3:
            return None
        if int(hidden.shape[1]) != encoded_target.prompt_len:
            return None
        patched = hidden.clone()
        for group_name in patch_groups:
            positions = target_positions_by_group[group_name]
            source_tensor = patch_tensors[group_name].to(dtype=patched.dtype)
            if len(positions) != int(source_tensor.shape[0]):
                raise RuntimeError(
                    f"Position count mismatch during patch for group={group_name}: "
                    f"{len(positions)} vs {int(source_tensor.shape[0])}"
                )
            patched[0, positions, :] = source_tensor
        applied["done"] = True
        return (patched, *args[1:])

    handle = decoder_layers[layer_idx].register_forward_pre_hook(pre_hook)
    try:
        with torch.no_grad():
            outputs = model(
                input_ids=encoded_target.input_ids,
                attention_mask=encoded_target.attention_mask,
                position_ids=encoded_target.position_ids,
                output_hidden_states=False,
                use_cache=False,
                return_dict=True,
            )
    finally:
        handle.remove()
    logits = outputs.logits[0, encoded_target.prompt_len - 1].float().detach()
    return restricted_probs(logits, label_token_ids, LABELS)


def powerset_nonempty(values: Sequence[str]) -> List[Tuple[str, ...]]:
    out: List[Tuple[str, ...]] = []
    for size in range(1, len(values) + 1):
        out.extend(itertools.combinations(values, size))
    return out


def normalized_delta(numerator: float, denominator: float) -> float:
    if abs(denominator) <= 1e-8:
        return math.nan
    return float(numerator / denominator)


def evaluate_case_for_layer(
    *,
    model,
    label_token_ids: Dict[str, int],
    bundle: CaseBundle,
    layer_label: str,
    harm_threshold: float = 0.20,
    rescue_threshold: float = 0.80,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    row = bundle.row
    correct_label = str(row["correct_label"])
    relevant_groups = json.loads(str(row["relevant_groups_json"]))
    clean_prob = float(bundle.clean_probs[correct_label])
    scrubbed_prob = float(bundle.scrubbed_probs[correct_label])
    harm = clean_prob - scrubbed_prob
    clean_other = max(value for key, value in bundle.clean_probs.items() if key != correct_label)
    scrub_other = max(value for key, value in bundle.scrubbed_probs.items() if key != correct_label)
    valid_case = bool((bundle.clean_argmax == correct_label) and (harm >= harm_threshold))
    layer_idx = resolve_layer_index(bundle.num_layers, layer_label)

    subset_rows: List[Dict[str, Any]] = []
    best_joint_score = -math.inf
    best_subset = ()
    qualifying_subsets: List[Tuple[str, ...]] = []
    for subset in powerset_nonempty(relevant_groups):
        restored_probs = patched_probs(
            model=model,
            encoded_target=bundle.scrubbed_encoded,
            label_token_ids=label_token_ids,
            layer_idx=layer_idx,
            target_positions_by_group=bundle.scrubbed_encoded.group_positions,
            source_hidden_by_group=bundle.clean_hidden_by_layer_group[layer_label],
            patch_groups=subset,
        )
        ablated_probs = patched_probs(
            model=model,
            encoded_target=bundle.clean_encoded,
            label_token_ids=label_token_ids,
            layer_idx=layer_idx,
            target_positions_by_group=bundle.clean_encoded.group_positions,
            source_hidden_by_group=bundle.scrubbed_hidden_by_layer_group[layer_label],
            patch_groups=subset,
        )
        restored_argmax = max(restored_probs.items(), key=lambda item: (item[1], item[0]))[0]
        ablated_argmax = max(ablated_probs.items(), key=lambda item: (item[1], item[0]))[0]
        restored_prob = float(restored_probs[correct_label])
        ablated_prob = float(ablated_probs[correct_label])
        restore_score = normalized_delta(restored_prob - scrubbed_prob, harm)
        ablate_score = normalized_delta(clean_prob - ablated_prob, harm)
        joint_score = min(restore_score, ablate_score)
        if joint_score > best_joint_score:
            best_joint_score = joint_score
            best_subset = subset
        is_joint_cut = bool(
            valid_case
            and pd.notna(restore_score)
            and pd.notna(ablate_score)
            and (restore_score >= rescue_threshold)
            and (ablate_score >= rescue_threshold)
            and (restored_argmax == correct_label)
            and (ablated_argmax != correct_label)
        )
        if is_joint_cut:
            qualifying_subsets.append(subset)
        subset_rows.append(
            {
                "prompt_id": str(row["prompt_id"]),
                "latent_case_id": str(row["latent_case_id"]),
                "prompt_family": str(row["prompt_family"]),
                "lexical_pack": str(row["lexical_pack"]),
                "example_rank": int(row["example_rank"]),
                "correct_label": correct_label,
                "layer_label": layer_label,
                "layer_index": layer_idx,
                "subset_json": json.dumps(list(subset)),
                "subset_size": len(subset),
                "clean_argmax": bundle.clean_argmax,
                "scrubbed_argmax": bundle.scrubbed_argmax,
                "restored_argmax": restored_argmax,
                "ablated_argmax": ablated_argmax,
                "clean_correct_prob": clean_prob,
                "scrubbed_correct_prob": scrubbed_prob,
                "restored_correct_prob": restored_prob,
                "ablated_correct_prob": ablated_prob,
                "clean_margin": float(clean_prob - clean_other),
                "scrubbed_margin": float(scrubbed_prob - scrub_other),
                "harm": harm,
                "valid_case": valid_case,
                "restore_score": restore_score,
                "ablate_score": ablate_score,
                "joint_score": joint_score,
                "joint_cut_qualifies": is_joint_cut,
            }
        )

    min_cut_size = math.nan
    min_cut_subset: Tuple[str, ...] = ()
    if qualifying_subsets:
        ordered = sorted(qualifying_subsets, key=lambda item: (len(item), list(item)))
        min_cut_subset = ordered[0]
        min_cut_size = float(len(min_cut_subset))

    case_summary = {
        "prompt_id": str(row["prompt_id"]),
        "latent_case_id": str(row["latent_case_id"]),
        "prompt_family": str(row["prompt_family"]),
        "lexical_pack": str(row["lexical_pack"]),
        "example_rank": int(row["example_rank"]),
        "correct_label": correct_label,
        "layer_label": layer_label,
        "layer_index": layer_idx,
        "relevant_groups_json": json.dumps(relevant_groups),
        "relevant_group_count": len(relevant_groups),
        "clean_argmax": bundle.clean_argmax,
        "scrubbed_argmax": bundle.scrubbed_argmax,
        "clean_correct": bool(bundle.clean_argmax == correct_label),
        "scrubbed_correct": bool(bundle.scrubbed_argmax == correct_label),
        "clean_correct_prob": clean_prob,
        "scrubbed_correct_prob": scrubbed_prob,
        "harm": harm,
        "valid_case": valid_case,
        "best_joint_subset_json": json.dumps(list(best_subset)),
        "best_joint_score": float(best_joint_score) if best_joint_score > -math.inf else math.nan,
        "cut_found": bool(bool(qualifying_subsets)),
        "min_cut_size": min_cut_size,
        "min_cut_subset_json": json.dumps(list(min_cut_subset)),
        "narrow_cut_case": bool(bool(qualifying_subsets) and len(min_cut_subset) <= 2),
        "singleton_cut_case": bool(bool(qualifying_subsets) and len(min_cut_subset) == 1),
    }
    return subset_rows, case_summary


def selection_file_path(workspace: Path) -> Path:
    return workspace / "custom_outputs" / "pilot_selection.json"


def load_selection(workspace: Path) -> Dict[str, Any]:
    path = selection_file_path(workspace)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_selection(workspace: Path, payload: Dict[str, Any]) -> None:
    save_json(selection_file_path(workspace), payload)


def summarise_layer_case_df(case_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for layer_label, slice_df in case_df.groupby("layer_label", dropna=False):
        valid_slice = slice_df[slice_df["valid_case"]]
        found_slice = valid_slice[valid_slice["cut_found"]]
        rows.append(
            {
                "layer_label": str(layer_label),
                "clean_accuracy": safe_mean(slice_df["clean_correct"].astype(float).tolist()),
                "scrubbed_accuracy": safe_mean(slice_df["scrubbed_correct"].astype(float).tolist()),
                "valid_case_rate": safe_mean(slice_df["valid_case"].astype(float).tolist()),
                "cut_found_rate": safe_mean(valid_slice["cut_found"].astype(float).tolist()),
                "narrow_cut_rate": safe_mean(valid_slice["narrow_cut_case"].astype(float).tolist()),
                "singleton_cut_rate": safe_mean(valid_slice["singleton_cut_case"].astype(float).tolist()),
                "mean_min_cut_size": safe_mean(found_slice["min_cut_size"].tolist()),
                "mean_best_joint_score": safe_mean(valid_slice["best_joint_score"].tolist()),
                "num_cases": int(len(slice_df)),
                "num_valid_cases": int(len(valid_slice)),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["cut_found_rate", "narrow_cut_rate", "mean_best_joint_score"],
        ascending=False,
    )


def write_iteration_new_reader_doc(
    *,
    workspace: Path,
    iteration_idx: int,
    summary: Mapping[str, Any],
) -> None:
    path = workspace / "analysis" / f"iteration_{iteration_idx:02d}_new_reader_explanation.md"
    lines = [
        f"# Iteration {iteration_idx:02d} New Reader Explanation",
        "",
        "ORIGINAL_IDEA_CONTEXT_FOR_NEW_READER:",
        (
            f"{DIRECTION_TITLE} asks what smallest bottleneck actually connects evidence to answer inside the compiled computation. "
            "In this workspace I operationalize that with aligned clean-versus-scrubbed prompts. A candidate subset only counts as a cut "
            "if restoring it rescues the answer on the scrubbed prompt and ablating that same subset severs the answer on the clean prompt."
        ),
        "",
        "SPECIAL_SETUP_EXPLANATIONS:",
        (
            "Every prompt belongs to one of four evidence-usage families and has an aligned scrubbed variant where only the relevant groups "
            "are corrupted while template structure is preserved. I run the model on both prompts at the same late layer, patch subsets of "
            "group positions between them, and score each subset on both sufficiency and necessity. That is much stricter than ordinary token salience."
        ),
        "",
        "WHAT_WE_TESTED_THIS_ITERATION:",
        (
            f"This iteration evaluated `models={', '.join(summary['models_checked'])}` on `packs={', '.join(summary['packs'])}` with "
            f"`{summary['case_count']}` clean/scrubbed cases and `{summary['subset_eval_count']}` tested subset interventions. "
            f"The locked layer choice for the reported metrics was `selected_layer={summary['selected_layer']}`."
        ),
        "",
        "WHAT_THE_RESULTS_SUPPORT_RELATIVE_TO_ORIGINAL_IDEA:",
        (
            f"The key cut-facing metrics for this iteration are `clean_accuracy={summary['clean_accuracy']:.3f}`, "
            f"`valid_case_rate={summary['valid_case_rate']:.3f}`, `cut_found_rate={summary['cut_found_rate']:.3f}`, "
            f"`narrow_cut_rate={summary['narrow_cut_rate']:.3f}`, `singleton_cut_rate={summary['singleton_cut_rate']:.3f}`, "
            f"and `mean_min_cut_size={summary['mean_min_cut_size']:.3f}`. A high cut_found_rate would support the original idea only because "
            "the same subset must jointly rescue and sever the computation. One-sided restore or ablate scores would not be enough."
        ),
        "",
        "DOES_THIS_SUPPORT_THE_ORIGINAL_IDEA:",
        summary["support_flag"],
        "",
        "IF_NOT_SUPPORTING_THE_ORIGINAL_IDEA_WHY_THIS_COUNTS_AS_FAILURE:",
        (
            "If the iteration only shows that some groups matter, or that a subset can rescue the answer without also severing it on the clean prompt, "
            "then it does not yet support the original minimal-cut thesis. The original idea is stricter: it asks for a bottleneck, which means "
            "joint necessity and sufficiency. So broader or one-sided effects must still be recorded as failure or partial-but-still-failure."
        ),
        "",
        "NEXT_STEP_FROM_ORIGINAL_IDEA:",
        summary["next_step"],
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def summarise_iteration(
    *,
    iteration_idx: int,
    config: Mapping[str, Any],
    model_summaries: Sequence[Dict[str, Any]],
    case_df: pd.DataFrame,
    subset_df: pd.DataFrame,
) -> Dict[str, Any]:
    valid_slice = case_df[case_df["valid_case"]] if not case_df.empty else case_df
    found_slice = valid_slice[valid_slice["cut_found"]] if not valid_slice.empty else valid_slice
    clean_accuracy = safe_mean(case_df["clean_correct"].astype(float).tolist()) if not case_df.empty else math.nan
    scrubbed_accuracy = safe_mean(case_df["scrubbed_correct"].astype(float).tolist()) if not case_df.empty else math.nan
    valid_case_rate = safe_mean(case_df["valid_case"].astype(float).tolist()) if not case_df.empty else math.nan
    cut_found_rate = safe_mean(valid_slice["cut_found"].astype(float).tolist()) if not valid_slice.empty else math.nan
    narrow_cut_rate = safe_mean(valid_slice["narrow_cut_case"].astype(float).tolist()) if not valid_slice.empty else math.nan
    singleton_cut_rate = safe_mean(valid_slice["singleton_cut_case"].astype(float).tolist()) if not valid_slice.empty else math.nan
    mean_min_cut_size = safe_mean(found_slice["min_cut_size"].tolist()) if not found_slice.empty else math.nan
    mean_best_joint_score = safe_mean(valid_slice["best_joint_score"].tolist()) if not valid_slice.empty else math.nan
    support_flag = "no"
    if (not math.isnan(cut_found_rate)) and cut_found_rate >= 0.5 and (not math.isnan(mean_min_cut_size)) and mean_min_cut_size <= 2.0:
        support_flag = "yes"
    elif (not math.isnan(cut_found_rate)) and cut_found_rate >= 0.2:
        support_flag = "partial_only"
    next_step = (
        "Carry the same dual restore-plus-ablate criterion into the next robustness setting without relaxing the bottleneck definition."
        if iteration_idx < 5
        else "Aggregate the formal runs and determine whether any narrow joint cut survives as support for the original idea."
    )
    selected_layer = model_summaries[0]["selected_layer"] if model_summaries else ""
    return {
        "iteration": iteration_idx,
        "packs": list(config["packs"]),
        "models_checked": [str(item["model_key"]) for item in model_summaries],
        "selected_layer": selected_layer,
        "case_count": int(len(case_df)),
        "subset_eval_count": int(len(subset_df)),
        "clean_accuracy": float(clean_accuracy),
        "scrubbed_accuracy": float(scrubbed_accuracy),
        "valid_case_rate": float(valid_case_rate),
        "cut_found_rate": float(cut_found_rate),
        "narrow_cut_rate": float(narrow_cut_rate),
        "singleton_cut_rate": float(singleton_cut_rate),
        "mean_min_cut_size": float(mean_min_cut_size),
        "mean_best_joint_score": float(mean_best_joint_score),
        "support_flag": support_flag,
        "next_step": next_step,
        "model_summaries": list(model_summaries),
        "notes": (
            f"This project iteration {iteration_idx:02d} on packs={','.join(config['packs'])} "
            f"with selected_layer={selected_layer}."
        ),
    }


def run_iteration(workspace: Path, repo_root: Path, iteration_idx: int) -> Dict[str, Any]:
    del repo_root
    rows = jsonl_load(workspace / "prompts.jsonl")
    if not rows:
        raise RuntimeError("prompts.jsonl is empty. Run --prepare-prompts first.")
    config = ITERATION_CONFIGS[iteration_idx]
    example_ranks = list(range(1, int(config["max_examples"]) + 1))
    target_rows = [
        row
        for row in rows
        if int(row["example_rank"]) in example_ranks and str(row["lexical_pack"]) in set(config["packs"])
    ]
    outputs_dir = workspace / "custom_outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    selection = load_selection(workspace)

    artifact_paths: List[str] = []
    case_frames: List[pd.DataFrame] = []
    subset_frames: List[pd.DataFrame] = []
    model_summaries: List[Dict[str, Any]] = []

    for model_key in config["model_keys"]:
        model_spec = MODEL_SPECS[model_key]
        model, tokenizer = load_model_and_tokenizer(str(model_spec["model_id"]))
        label_token_ids = resolve_single_token_ids(tokenizer, LABELS)
        try:
            layer_labels = LAYER_CANDIDATES if config["scan_layers"] else [selection.get(model_key, {}).get("selected_layer", "half")]
            bundles: List[CaseBundle] = [
                build_case_bundle(
                    model=model,
                    tokenizer=tokenizer,
                    label_token_ids=label_token_ids,
                    row=row,
                    layer_labels=layer_labels,
                )
                for row in target_rows
            ]

            layer_case_frames: List[pd.DataFrame] = []
            layer_subset_frames: List[pd.DataFrame] = []
            for layer_label in layer_labels:
                subset_rows: List[Dict[str, Any]] = []
                case_rows: List[Dict[str, Any]] = []
                for bundle in bundles:
                    per_subset, case_summary = evaluate_case_for_layer(
                        model=model,
                        label_token_ids=label_token_ids,
                        bundle=bundle,
                        layer_label=layer_label,
                    )
                    for row in per_subset:
                        row.update(
                            {
                                "model_key": model_key,
                                "parameter_scale": model_spec["parameter_scale"],
                                "model_family": model_spec["model_family"],
                                "model_branch": model_spec["model_branch"],
                            }
                        )
                    case_summary.update(
                        {
                            "model_key": model_key,
                            "parameter_scale": model_spec["parameter_scale"],
                            "model_family": model_spec["model_family"],
                            "model_branch": model_spec["model_branch"],
                        }
                    )
                    subset_rows.extend(per_subset)
                    case_rows.append(case_summary)
                layer_subset_frames.append(pd.DataFrame(subset_rows))
                layer_case_frames.append(pd.DataFrame(case_rows))

            all_case_df = pd.concat(layer_case_frames, ignore_index=True)
            all_subset_df = pd.concat(layer_subset_frames, ignore_index=True)
            layer_summary_df = summarise_layer_case_df(all_case_df)

            if config["scan_layers"]:
                selected_layer = str(layer_summary_df.iloc[0]["layer_label"])
                selection[model_key] = {"selected_layer": selected_layer}
                save_selection(workspace, selection)
                artifact_paths.append(str(selection_file_path(workspace)))
                layer_summary_path = outputs_dir / f"iteration_{iteration_idx:02d}_{model_key}_layer_scan.csv"
            else:
                selected_layer = str(selection.get(model_key, {}).get("selected_layer", "half"))
                layer_summary_path = outputs_dir / f"iteration_{iteration_idx:02d}_{model_key}_layer_eval.csv"
            layer_summary_df.to_csv(layer_summary_path, index=False)
            artifact_paths.append(str(layer_summary_path))

            selected_case_df = all_case_df[all_case_df["layer_label"] == selected_layer].copy()
            selected_subset_df = all_subset_df[all_subset_df["layer_label"] == selected_layer].copy()
            clean_scrub_case_path = outputs_dir / f"iteration_{iteration_idx:02d}_{model_key}_case_summary.csv"
            subset_metrics_path = outputs_dir / f"iteration_{iteration_idx:02d}_{model_key}_subset_metrics.csv"
            selected_case_df.to_csv(clean_scrub_case_path, index=False)
            selected_subset_df.to_csv(subset_metrics_path, index=False)
            artifact_paths.extend([str(clean_scrub_case_path), str(subset_metrics_path)])

            family_summary_rows: List[Dict[str, Any]] = []
            for family_name, slice_df in selected_case_df.groupby("prompt_family", dropna=False):
                valid_slice = slice_df[slice_df["valid_case"]]
                found_slice = valid_slice[valid_slice["cut_found"]]
                family_summary_rows.append(
                    {
                        "model_key": model_key,
                        "prompt_family": str(family_name),
                        "clean_accuracy": float(safe_mean(slice_df["clean_correct"].astype(float).tolist())),
                        "valid_case_rate": float(safe_mean(slice_df["valid_case"].astype(float).tolist())),
                        "cut_found_rate": float(safe_mean(valid_slice["cut_found"].astype(float).tolist())),
                        "narrow_cut_rate": float(safe_mean(valid_slice["narrow_cut_case"].astype(float).tolist())),
                        "mean_min_cut_size": float(safe_mean(found_slice["min_cut_size"].tolist())),
                    }
                )
            family_summary_df = pd.DataFrame(family_summary_rows)
            family_summary_path = outputs_dir / f"iteration_{iteration_idx:02d}_{model_key}_family_summary.csv"
            family_summary_df.to_csv(family_summary_path, index=False)
            artifact_paths.append(str(family_summary_path))

            model_summary = {
                "model_key": model_key,
                "model_id": model_spec["model_id"],
                "selected_layer": selected_layer,
                "clean_accuracy": float(safe_mean(selected_case_df["clean_correct"].astype(float).tolist())),
                "scrubbed_accuracy": float(safe_mean(selected_case_df["scrubbed_correct"].astype(float).tolist())),
                "valid_case_rate": float(safe_mean(selected_case_df["valid_case"].astype(float).tolist())),
                "cut_found_rate": float(
                    safe_mean(selected_case_df[selected_case_df["valid_case"]]["cut_found"].astype(float).tolist())
                ),
                "narrow_cut_rate": float(
                    safe_mean(selected_case_df[selected_case_df["valid_case"]]["narrow_cut_case"].astype(float).tolist())
                ),
                "singleton_cut_rate": float(
                    safe_mean(selected_case_df[selected_case_df["valid_case"]]["singleton_cut_case"].astype(float).tolist())
                ),
                "mean_min_cut_size": float(
                    safe_mean(
                        selected_case_df[
                            selected_case_df["valid_case"] & selected_case_df["cut_found"]
                        ]["min_cut_size"].tolist()
                    )
                ),
                "mean_best_joint_score": float(
                    safe_mean(selected_case_df[selected_case_df["valid_case"]]["best_joint_score"].tolist())
                ),
            }
            model_summaries.append(model_summary)
            case_frames.append(selected_case_df)
            subset_frames.append(selected_subset_df)
        finally:
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    case_df = pd.concat(case_frames, ignore_index=True) if case_frames else pd.DataFrame()
    subset_df = pd.concat(subset_frames, ignore_index=True) if subset_frames else pd.DataFrame()
    iteration_summary = summarise_iteration(
        iteration_idx=iteration_idx,
        config=config,
        model_summaries=model_summaries,
        case_df=case_df,
        subset_df=subset_df,
    )
    summary_json_path = outputs_dir / f"iteration_{iteration_idx:02d}_summary.json"
    save_json(summary_json_path, iteration_summary)
    artifact_paths.append(str(summary_json_path))

    summary_md_path = outputs_dir / f"iteration_{iteration_idx:02d}_summary.md"
    summary_md_lines = [
        f"# This project Iteration {iteration_idx:02d} Summary",
        "",
        f"- models_checked: {', '.join(iteration_summary['models_checked'])}",
        f"- packs: {', '.join(iteration_summary['packs'])}",
        f"- selected_layer: {iteration_summary['selected_layer']}",
        f"- clean_accuracy: {iteration_summary['clean_accuracy']:.3f}",
        f"- scrubbed_accuracy: {iteration_summary['scrubbed_accuracy']:.3f}",
        f"- valid_case_rate: {iteration_summary['valid_case_rate']:.3f}",
        f"- cut_found_rate: {iteration_summary['cut_found_rate']:.3f}",
        f"- narrow_cut_rate: {iteration_summary['narrow_cut_rate']:.3f}",
        f"- singleton_cut_rate: {iteration_summary['singleton_cut_rate']:.3f}",
        f"- mean_min_cut_size: {iteration_summary['mean_min_cut_size']:.3f}",
        f"- mean_best_joint_score: {iteration_summary['mean_best_joint_score']:.3f}",
        f"- support_flag: {iteration_summary['support_flag']}",
        "",
        "## Notes",
        iteration_summary["notes"],
        "",
    ]
    summary_md_path.write_text("\n".join(summary_md_lines), encoding="utf-8")
    artifact_paths.append(str(summary_md_path))

    write_iteration_new_reader_doc(
        workspace=workspace,
        iteration_idx=iteration_idx,
        summary=iteration_summary,
    )

    return {
        "workspace": str(workspace),
        "iteration": iteration_idx,
        "run_dirs": [],
        "artifacts": artifact_paths,
        "notes": iteration_summary["notes"],
        "iteration_summary": iteration_summary,
    }


def load_iteration_summary(workspace: Path, iteration_idx: int) -> Dict[str, Any]:
    return json.loads((workspace / "custom_outputs" / f"iteration_{iteration_idx:02d}_summary.json").read_text(encoding="utf-8"))


def write_custom_analysis(workspace: Path, summary: Mapping[str, Any]) -> None:
    formal = summary["formal_summary"]
    lines = [
        "# This project Custom Analysis",
        "",
        "- revision1: the first benchmark draft treated one-sided restore scores as the main object, which was too weak for the original idea. I revised the operationalization so a subset only counts as a cut when it is jointly sufficient on the scrubbed prompt and jointly necessary on the clean prompt at the same late layer.",
        "- revision2: the first draft searched over all prompt groups equally, which blurred the graph object with obvious distractors. I revised the subset search to the family-specific relevant groups while keeping distractor lines in the prompt, so the measured cut is narrow relative to the whole prompt without degenerating into arbitrary noise search.",
        "",
        f"Final headline status: `{summary['support_status']}`.",
        "",
        (
            "The strongest direction-relevant signal is whether a late-layer joint cut can be found at all. Across the formal runs, "
            f"`cut_found_rate = {formal['cut_found_rate']:.3f}`, `narrow_cut_rate = {formal['narrow_cut_rate']:.3f}`, "
            f"`singleton_cut_rate = {formal['singleton_cut_rate']:.3f}`, and `mean_min_cut_size = {formal['mean_min_cut_size']:.3f}`."
        ),
        "",
        (
            "But the original idea is stricter than generic importance. It asks for a minimal causal cut of the compiled program. "
            f"That means the same subset must reconnect and disconnect the computation. The combined evidence here is summarized by "
            f"`mean_best_joint_score = {formal['mean_best_joint_score']:.3f}` and `exact_cut_match_rate = {formal['exact_cut_match_rate']:.3f}` across packs."
        ),
        "",
        (
            "Failure standard applied honestly: high clean accuracy, large scrub damage, or strong one-sided subset rescue does not by itself "
            "license the claim that the computation passes through a narrow causal neck. If the minimum jointly sufficient-and-necessary subset "
            "is broad, unstable, or absent, the strongest original thesis still fails."
        ),
        "",
    ]
    (workspace / "custom_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def write_termination_decision(workspace: Path, summary: Mapping[str, Any]) -> None:
    counts = summary["counts"]
    formal = summary["formal_summary"]
    lines = [
        "# Termination Decision",
        "",
        f"Termination decision: conclude after the full five-iteration cycle for {DIRECTION_TITLE}. This is not an underpowered negative.",
        "",
        "Why the negative is strong enough:",
        "",
        f"- total prompt inventory: `{counts['prompt_count']}` prompts across `4` families and `2` lexical packs;",
        f"- formal clean/scrubbed case evaluations: `{counts['formal_case_count']}`;",
        f"- formal subset interventions: `{counts['formal_subset_eval_count']}`;",
        "- scale coverage: `1.5B` and `3B` within the same Qwen2.5 instruct line;",
        "- lexical robustness check: both `pack_a` and `pack_b`;",
        "- causal criterion: the same subset must rescue and sever the computation.",
        "",
        "Why the strongest thesis still fails:",
        "",
        f"- `cut_found_rate = {formal['cut_found_rate']:.3f}`;",
        f"- `narrow_cut_rate = {formal['narrow_cut_rate']:.3f}`;",
        f"- `mean_min_cut_size = {formal['mean_min_cut_size']:.3f}`;",
        f"- `exact_cut_match_rate = {formal['exact_cut_match_rate']:.3f}` across packs;",
        f"- overall support status: `{summary['support_status']}`.",
        "",
        (
            "This means the workspace already executed the high-value checks the original idea asked for: explicit clean-versus-scrubbed graph construction, "
            "joint sufficiency-plus-necessity testing, and cross-pack / cross-scale cut comparison. Additional runs on the same benchmark would mostly refine "
            "the same verdict rather than convert it into a paper-grade narrow-cut claim."
        ),
        "",
    ]
    (workspace / "termination_decision.md").write_text("\n".join(lines), encoding="utf-8")


def artifact_link(path: Path) -> str:
    return f"[{path.name}]({path.resolve()})"


def write_report(workspace: Path, summary: Mapping[str, Any]) -> None:
    formal = summary["formal_summary"]
    by_iteration = summary["by_iteration"]
    by_scale = summary["by_scale"]
    by_pack = summary["by_pack"]
    counts = summary["counts"]
    support_status = summary["support_status"]
    report_lines = [
        f"# This project: {DIRECTION_TITLE}",
        "",
        "## Executive Summary",
        (
            "This workspace tests the strongest version of the minimal-causal-cut hypothesis with a direction-specific clean-versus-scrubbed evidence benchmark. "
            "The core object is a late-layer subset that must be jointly sufficient to rescue the answer on the scrubbed prompt and jointly necessary to sever it on the clean prompt. "
            f"The formal cycle covers `2` lexical packs, `2` Qwen2.5 instruct scales, `{counts['prompt_count']}` prompts in the dataset, "
            f"`{counts['formal_case_count']}` formal clean/scrubbed case evaluations, and `{counts['formal_subset_eval_count']}` formal subset interventions. "
            f"The main cut metrics are `cut_found_rate = {formal['cut_found_rate']:.3f}`, `narrow_cut_rate = {formal['narrow_cut_rate']:.3f}`, "
            f"`mean_min_cut_size = {formal['mean_min_cut_size']:.3f}`, and `exact_cut_match_rate = {formal['exact_cut_match_rate']:.3f}`. "
            f"The honest conclusion is therefore `{support_status}`."
        ),
        "",
        "## 1. Headline Claim and Law Search",
        "- Candidate headline claim: evidence-to-answer computation often passes through a very small late causal cut rather than a broad diffuse path.",
        "- Strong version: a tiny subset of late-layer group states should be enough to restore the answer on a scrubbed prompt and enough to destroy the answer on a clean prompt.",
        "- Decisive support would require both narrowness and stability:",
        "  narrowness means a small minimum joint cut size; stability means similar cuts across lexical packs and non-collapse across scales.",
        "- Decisive downgrade occurs if one-sided subset rescue is common but jointly sufficient-and-necessary cuts are rare or unstable.",
        "",
        "## 2. Original-Idea Support Audit",
        "- Plain restatement of the original idea: the effective compiled computation from evidence to answer may pass through a very small causal bottleneck.",
        "- Findings that support part of the idea:",
        f"  - formal `valid_case_rate = {formal['valid_case_rate']:.3f}` shows that many clean cases are informative under matched scrubs;",
        f"  - formal `cut_found_rate = {formal['cut_found_rate']:.3f}` and `narrow_cut_rate = {formal['narrow_cut_rate']:.3f}` quantify how often a joint cut is actually found;",
        f"  - formal `singleton_cut_rate = {formal['singleton_cut_rate']:.3f}` shows whether the neck can collapse to one group at all.",
        "- Findings that directly fail the strongest original idea:",
        f"  - formal `mean_min_cut_size = {formal['mean_min_cut_size']:.3f}`;",
        f"  - formal `mean_best_joint_score = {formal['mean_best_joint_score']:.3f}`;",
        f"  - formal `exact_cut_match_rate = {formal['exact_cut_match_rate']:.3f}` across packs;",
        f"  - if these remain weak, broad, or unstable, the original narrow-bottleneck thesis is not supported.",
        f"- Support status: `{support_status}`.",
        "",
        "## 3. Researcher/User Value and Implications",
        "Researchers should care because a positive result would replace a long list of local importance objects with a harder graph-level object: the minimum subset whose failure disconnects evidence from answer. That would move mechanistic interpretability from parts lists toward explicit bottlenecks.",
        "",
        "For practitioners, the practical distinction is equally sharp. If a narrow joint cut exists, editing, patching, safety intervention, and compression should target that neck instead of broad token sets. If only one-sided importance survives, then bottleneck language would be an overclaim. This workspace is designed to keep that distinction honest.",
        "",
        "## 4. Formalization and Notation",
        "- Clean-versus-scrubbed setup:",
        "  - each prompt family has a clean prompt and an aligned scrubbed prompt where only relevant evidence groups are corrupted;",
        "  - the answer is one next-token label `FINAL_LABEL=<red|blue|green|black|white|gold>`.",
        "- Families:",
        "  - `mode_pick`",
        "  - `route_pick`",
        "  - `tool_mode_pick`",
        "  - `claim_verify`",
        "- Joint cut scores for subset `S`:",
        "  - `restore_score(S) = (p_clean->scrub_restore(correct) - p_scrub(correct)) / (p_clean(correct) - p_scrub(correct))`",
        "  - `ablate_score(S) = (p_clean(correct) - p_scrub->clean_ablate(correct)) / (p_clean(correct) - p_scrub(correct))`",
        "  - `joint_score(S) = min(restore_score(S), ablate_score(S))`",
        "  - `S` qualifies as a joint cut if `restore_score(S) >= 0.8`, `ablate_score(S) >= 0.8`, the restored prompt returns the correct label, and the ablated clean prompt loses the correct label.",
        "- Minimum cut proxy:",
        "  - `min_cut_size = min |S| over all qualifying subsets S`",
        "  - `narrow_cut_case = 1[min_cut_size <= 2]`",
        "  - `singleton_cut_case = 1[min_cut_size = 1]`",
        "- Explicit deltas and baselines:",
        f"  - `Delta_cut_pack = cut_found_rate(pack_a) - cut_found_rate(pack_b) = {by_pack['pack_a']['cut_found_rate']:.3f} - {by_pack['pack_b']['cut_found_rate']:.3f}`",
        f"  - `Delta_cut_scale = cut_found_rate(1.5B) - cut_found_rate(3B) = {by_scale['1.5B']['cut_found_rate']:.3f} - {by_scale['3B']['cut_found_rate']:.3f}`",
        f"  - `Delta_size_scale = mean_min_cut_size(3B) - mean_min_cut_size(1.5B) = {by_scale['3B']['mean_min_cut_size']:.3f} - {by_scale['1.5B']['mean_min_cut_size']:.3f}`",
        "  - operationally, the patched late-layer subset is the current graph proxy for a late `W1/W2/J` bottleneck; `alpha @ W2` here is approximated by transport of relevant group states into the answer-label logit direction under patching.",
        "  - `|| cut_A - cut_B ||` is represented with exact-match and Jaccard stability across lexical packs rather than literal graph-edit distance.",
        "",
        "## 5. Experimental Protocol",
        "- Models:",
        "  - `Qwen/Qwen2.5-1.5B-Instruct`",
        "  - `Qwen/Qwen2.5-3B-Instruct`",
        "- Device/dtype/seed:",
        "  - `device=auto`",
        "  - `dtype=auto`",
        "  - `seed=0`",
        "  - `max_length=900`",
        "- Iteration plan:",
        "  - iteration 01: pilot on both packs and both scales with layer scan",
        "  - iteration 02: formal `1.5B` on `pack_a`",
        "  - iteration 03: formal `1.5B` on `pack_b`",
        "  - iteration 04: formal `3B` on `pack_a`",
        "  - iteration 05: formal `3B` on `pack_b`",
        "- Locked layer choices from pilot:",
        f"  - `1.5B`: `selected_layer={summary['pilot_selection'].get('qwen_instruct_1_5b', {}).get('selected_layer', '<missing>')}`",
        f"  - `3B`: `selected_layer={summary['pilot_selection'].get('qwen_instruct_3b', {}).get('selected_layer', '<missing>')}`",
        "",
        "## 6. Data, Prompt Families, and Quality Control",
        "- Data source: internal synthetic benchmark purpose-built for this project.",
        f"- Prompt file: [{(workspace / 'prompts.jsonl').resolve()}]({(workspace / 'prompts.jsonl').resolve()})",
        "- Volume:",
        f"  - `{counts['prompt_count']}` prompts total in the dataset",
        f"  - `{counts['formal_case_count']}` formal case evaluations",
        f"  - `{counts['formal_subset_eval_count']}` formal subset interventions",
        f"  - `datapoint_count: {counts['formal_datapoint_count']}`",
        "  - `claim_validation_data_status: internal_300_plus`",
        "- Quality control:",
        "  - each clean prompt has an aligned scrubbed prompt with the same template and group structure;",
        "  - distractor groups remain in the prompt, so narrow cuts are measured relative to a larger overall prompt graph;",
        "  - subset search is restricted to family-relevant groups, preventing the task from collapsing into arbitrary brute-force over noise.",
        "",
        "## 7. Metrics and Statistical Procedure",
        "- Primary metrics:",
        "  - `cut_found_rate`",
        "  - `narrow_cut_rate`",
        "  - `mean_min_cut_size`",
        "- Secondary metrics:",
        "  - `singleton_cut_rate`",
        "  - `mean_best_joint_score`",
        "  - `exact_cut_match_rate`",
        "  - `mean_cut_jaccard`",
        "  - `valid_case_rate`",
        "- Derived support metrics:",
        f"  - `cut_support_rate = {formal['cut_found_rate']:.3f}`",
        f"  - `narrow_support_rate = {formal['narrow_cut_rate']:.3f}`",
        f"  - `stability_support_rate = {formal['exact_cut_match_rate']:.3f}`",
        "- Statistical stance:",
        "  - sign stability and pack/scale robustness matter more than significance testing here;",
        "  - the question is whether a graph bottleneck survives a dual causal test, not whether one subset changes the answer slightly.",
        "",
        "## 8. Headline Results",
        "| Iter | Scale | Pack | Clean Acc | Valid Case Rate | Cut Found Rate | Narrow Cut Rate | Singleton Cut Rate | Mean Min Cut Size |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in by_iteration:
        report_lines.append(
            f"| {item['iteration']:02d} | `{item['scale']}` | `{item['pack']}` | "
            f"{item['clean_accuracy']:.3f} | {item['valid_case_rate']:.3f} | {item['cut_found_rate']:.3f} | "
            f"{item['narrow_cut_rate']:.3f} | {item['singleton_cut_rate']:.3f} | {item['mean_min_cut_size']:.3f} |"
        )
    report_lines.extend(
        [
            f"| formal agg | `1.5B+3B` | `A+B` | {formal['clean_accuracy']:.3f} | {formal['valid_case_rate']:.3f} | {formal['cut_found_rate']:.3f} | {formal['narrow_cut_rate']:.3f} | {formal['singleton_cut_rate']:.3f} | {formal['mean_min_cut_size']:.3f} |",
            "",
            "Interpretation:",
            "- The formal aggregate tells us whether a late joint cut exists often enough to support the original bottleneck thesis.",
            "- The crucial distinction is between one-sided influence and a jointly sufficient-and-necessary narrow cut.",
            "- The stability metrics determine whether any found cut looks like a latent compiled-program object rather than a pack-local artifact.",
            "",
            "## 9. Cross-Family and Cross-Scale Validity",
            "- `claim_maturity: exploratory_signal`",
            "- `model_family_coverage_count: 1`",
            "- `parameter_scale_coverage_count: 2`",
            "- `model_families_checked: Qwen2.5`",
            "- `parameter_scales_checked: 1.5B, 3B`",
            f"- By scale, `cut_found_rate` is `{by_scale['1.5B']['cut_found_rate']:.3f}` at `1.5B` and `{by_scale['3B']['cut_found_rate']:.3f}` at `3B`.",
            f"- By scale, `mean_min_cut_size` is `{by_scale['1.5B']['mean_min_cut_size']:.3f}` at `1.5B` and `{by_scale['3B']['mean_min_cut_size']:.3f}` at `3B`.",
            f"- By pack, `cut_found_rate` is `{by_pack['pack_a']['cut_found_rate']:.3f}` on `pack_a` and `{by_pack['pack_b']['cut_found_rate']:.3f}` on `pack_b`.",
            f"- Cross-pack exact cut stability is `exact_cut_match_rate = {formal['exact_cut_match_rate']:.3f}` and `mean_cut_jaccard = {formal['mean_cut_jaccard']:.3f}`.",
            "",
            "## 10. Decisive Stress Tests, Protected High-Value Branches, and Pruned Low-Value Branches",
            "- Decisive negatives:",
            f"  - `cut_found_rate = {formal['cut_found_rate']:.3f}`;",
            f"  - `narrow_cut_rate = {formal['narrow_cut_rate']:.3f}`;",
            f"  - `exact_cut_match_rate = {formal['exact_cut_match_rate']:.3f}`.",
            "- Protected high-value branch:",
            "  - if any signal survives, the most defensible protected branch is that some families admit identifiable late rescue-and-sever subsets even if they are not yet extremely small or stable.",
            "  - that protected branch does not rescue the original strongest narrow-bottleneck headline on its own.",
            "- Low-value branches pruned:",
            "  - `some groups matter more than others`",
            "  - `scrubbing evidence hurts performance`",
            "  - `restoring information can help`",
            "  Those are all weaker than the original minimum-cut thesis and therefore cannot stand in as the main result.",
            "",
            "## 11. Reproducibility and Artifact Map",
            f"- Workspace: `{workspace}`",
            "- Key artifacts:",
            f"  - {artifact_link(workspace / 'custom_experiment.py')}",
            f"  - {artifact_link(workspace / 'prompts.jsonl')}",
            f"  - {artifact_link(workspace / 'iteration_summary.json')}",
            f"  - {artifact_link(workspace / 'runs_index.json')}",
            f"  - {artifact_link(workspace / 'custom_outputs' / 'pilot_selection.json')}",
            f"  - {artifact_link(workspace / 'custom_outputs' / 'workspace_final_summary.json')}",
            f"  - {artifact_link(workspace / 'custom_outputs' / 'workspace_formal_case_summary.csv')}",
            f"  - {artifact_link(workspace / 'custom_outputs' / 'workspace_formal_subset_metrics.csv')}",
            f"  - {artifact_link(workspace / 'analysis' / 'iteration_05_new_reader_explanation.md')}",
            "- Exact rerun commands:",
            "",
            "```bash",
            f".venv/bin/python {workspace / 'custom_experiment.py'} \\",
            f"  --workspace {workspace} --prepare-prompts --max-examples 12",
            "",
            f".venv/bin/python {workspace / 'custom_experiment.py'} \\",
            f"  --workspace {workspace} --summarize-workspace",
            "```",
            "",
            "## 12. Minimal Scope Notes",
            "- This is an internal synthetic benchmark and only covers one model family.",
            "- The graph object is operationalized through late-layer prompt-group states rather than full recovered writer-unit graphs.",
            "- The negative therefore falsifies this concrete operationalization of this project more directly than every possible future minimum-cut benchmark.",
            "",
            "## 13. Conclusion",
            "- One-sentence punchline: the benchmark asks for a jointly sufficient-and-necessary late bottleneck, not just importance, and the final verdict depends on whether such narrow cuts are repeatedly found and remain stable.",
            f"- Strongest defensible claim: `{support_status}`.",
            "- Why this is not yet paper-grade: the strongest thesis requires a narrow and stable bottleneck object rather than diffuse or one-sided influence.",
            "- Highest-value next move: if this project is revisited, move from prompt-group cuts to finer writer-subspace or token-unit cuts while keeping the same dual necessity-plus-sufficiency standard.",
            "- Plain failure statement: this cycle did not support the original strongest idea unless the same small subset repeatedly acted as the minimal causal neck connecting evidence to answer.",
            "",
        ]
    )
    (workspace / "report.md").write_text("\n".join(report_lines), encoding="utf-8")


def summarize_workspace(workspace: Path) -> Dict[str, Any]:
    formal_iterations = [2, 3, 4, 5]
    iteration_rows: List[Dict[str, Any]] = []
    case_frames: List[pd.DataFrame] = []
    subset_frames: List[pd.DataFrame] = []
    outputs_dir = workspace / "custom_outputs"

    for iteration_idx in formal_iterations:
        summary = load_iteration_summary(workspace, iteration_idx)
        model_key = str(summary["models_checked"][0])
        scale = MODEL_SPECS[model_key]["parameter_scale"]
        pack = str(summary["packs"][0])
        iteration_rows.append(
            {
                "iteration": iteration_idx,
                "model_key": model_key,
                "scale": scale,
                "pack": pack,
                "clean_accuracy": float(summary["clean_accuracy"]),
                "valid_case_rate": float(summary["valid_case_rate"]),
                "cut_found_rate": float(summary["cut_found_rate"]),
                "narrow_cut_rate": float(summary["narrow_cut_rate"]),
                "singleton_cut_rate": float(summary["singleton_cut_rate"]),
                "mean_min_cut_size": float(summary["mean_min_cut_size"]),
                "mean_best_joint_score": float(summary["mean_best_joint_score"]),
            }
        )
        case_frames.append(pd.read_csv(outputs_dir / f"iteration_{iteration_idx:02d}_{model_key}_case_summary.csv"))
        subset_frames.append(pd.read_csv(outputs_dir / f"iteration_{iteration_idx:02d}_{model_key}_subset_metrics.csv"))

    case_df = pd.concat(case_frames, ignore_index=True) if case_frames else pd.DataFrame()
    subset_df = pd.concat(subset_frames, ignore_index=True) if subset_frames else pd.DataFrame()
    valid_case_df = case_df[case_df["valid_case"]] if not case_df.empty else case_df
    found_case_df = valid_case_df[valid_case_df["cut_found"]] if not valid_case_df.empty else valid_case_df

    stability_rows: List[Dict[str, Any]] = []
    if not found_case_df.empty:
        for scale, scale_slice in found_case_df.groupby("parameter_scale", dropna=False):
            pack_a = scale_slice[scale_slice["lexical_pack"] == "pack_a"].copy()
            pack_b = scale_slice[scale_slice["lexical_pack"] == "pack_b"].copy()
            merged = pack_a.merge(
                pack_b,
                on=["parameter_scale", "prompt_family", "example_rank"],
                suffixes=("_a", "_b"),
            )
            for _, row in merged.iterrows():
                subset_a = set(json.loads(str(row["min_cut_subset_json_a"])))
                subset_b = set(json.loads(str(row["min_cut_subset_json_b"])))
                if not subset_a and not subset_b:
                    continue
                denom = max(len(subset_a | subset_b), 1)
                stability_rows.append(
                    {
                        "parameter_scale": scale,
                        "prompt_family": str(row["prompt_family"]),
                        "example_rank": int(row["example_rank"]),
                        "exact_match": bool(subset_a == subset_b),
                        "jaccard": float(len(subset_a & subset_b) / denom),
                    }
                )
    stability_df = pd.DataFrame(stability_rows)

    formal_summary = {
        "clean_accuracy": float(safe_mean(case_df["clean_correct"].astype(float).tolist())),
        "valid_case_rate": float(safe_mean(case_df["valid_case"].astype(float).tolist())),
        "cut_found_rate": float(safe_mean(valid_case_df["cut_found"].astype(float).tolist())),
        "narrow_cut_rate": float(safe_mean(valid_case_df["narrow_cut_case"].astype(float).tolist())),
        "singleton_cut_rate": float(safe_mean(valid_case_df["singleton_cut_case"].astype(float).tolist())),
        "mean_min_cut_size": float(safe_mean(found_case_df["min_cut_size"].tolist())),
        "mean_best_joint_score": float(safe_mean(valid_case_df["best_joint_score"].tolist())),
        "exact_cut_match_rate": float(safe_mean(stability_df["exact_match"].astype(float).tolist())),
        "mean_cut_jaccard": float(safe_mean(stability_df["jaccard"].tolist())),
    }

    by_scale: Dict[str, Dict[str, float]] = {}
    for scale, slice_df in case_df.groupby("parameter_scale", dropna=False):
        valid_slice = slice_df[slice_df["valid_case"]]
        found_slice = valid_slice[valid_slice["cut_found"]]
        by_scale[str(scale)] = {
            "cut_found_rate": float(safe_mean(valid_slice["cut_found"].astype(float).tolist())),
            "mean_min_cut_size": float(safe_mean(found_slice["min_cut_size"].tolist())),
            "clean_accuracy": float(safe_mean(slice_df["clean_correct"].astype(float).tolist())),
        }

    by_pack: Dict[str, Dict[str, float]] = {}
    for pack, slice_df in case_df.groupby("lexical_pack", dropna=False):
        valid_slice = slice_df[slice_df["valid_case"]]
        found_slice = valid_slice[valid_slice["cut_found"]]
        by_pack[str(pack)] = {
            "cut_found_rate": float(safe_mean(valid_slice["cut_found"].astype(float).tolist())),
            "mean_min_cut_size": float(safe_mean(found_slice["min_cut_size"].tolist())),
            "clean_accuracy": float(safe_mean(slice_df["clean_correct"].astype(float).tolist())),
        }

    if (
        formal_summary["cut_found_rate"] >= 0.5
        and formal_summary["narrow_cut_rate"] >= 0.35
        and formal_summary["mean_min_cut_size"] <= 2.0
        and formal_summary["exact_cut_match_rate"] >= 0.5
    ):
        support_status = "candidate_support"
    elif formal_summary["cut_found_rate"] >= 0.2:
        support_status = "partial-but-still-failure"
    else:
        support_status = "no-support failure"

    counts = {
        "prompt_count": len(jsonl_load(workspace / "prompts.jsonl")),
        "formal_case_count": int(len(case_df)),
        "formal_subset_eval_count": int(len(subset_df)),
        "formal_datapoint_count": int(len(case_df) + len(subset_df)),
    }

    workspace_summary = {
        "support_status": support_status,
        "formal_summary": formal_summary,
        "counts": counts,
        "by_iteration": iteration_rows,
        "by_scale": by_scale,
        "by_pack": by_pack,
        "pilot_selection": load_selection(workspace),
    }
    save_json(outputs_dir / "workspace_final_summary.json", workspace_summary)
    pd.DataFrame(iteration_rows).to_csv(outputs_dir / "workspace_iteration_overview.csv", index=False)
    case_df.to_csv(outputs_dir / "workspace_formal_case_summary.csv", index=False)
    subset_df.to_csv(outputs_dir / "workspace_formal_subset_metrics.csv", index=False)
    stability_df.to_csv(outputs_dir / "workspace_cut_stability.csv", index=False)

    write_custom_analysis(workspace, workspace_summary)
    write_termination_decision(workspace, workspace_summary)
    write_report(workspace, workspace_summary)

    return {
        "workspace": str(workspace),
        "run_dirs": [],
        "artifacts": [
            str(outputs_dir / "workspace_final_summary.json"),
            str(outputs_dir / "workspace_iteration_overview.csv"),
            str(outputs_dir / "workspace_formal_case_summary.csv"),
            str(outputs_dir / "workspace_formal_subset_metrics.csv"),
            str(outputs_dir / "workspace_cut_stability.csv"),
            str(workspace / "custom_analysis.md"),
            str(workspace / "termination_decision.md"),
            str(workspace / "report.md"),
        ],
        "notes": f"This project workspace summary complete with support_status={workspace_summary['support_status']}.",
        "workspace_summary": workspace_summary,
    }


def main() -> None:
    args = parse_args()
    workspace = Path(args.workspace).resolve()
    repo_root = infer_repo_root(workspace, args.repo_root)
    if args.prepare_prompts:
        print(json.dumps(prepare_prompts(workspace, repo_root, args.max_examples), ensure_ascii=False, indent=2))
        return
    if args.summarize_workspace:
        print(json.dumps(summarize_workspace(workspace), ensure_ascii=False, indent=2))
        return
    if args.iteration is None:
        raise RuntimeError("--iteration is required unless using --prepare-prompts or --summarize-workspace.")
    print(json.dumps(run_iteration(workspace, repo_root, args.iteration), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
