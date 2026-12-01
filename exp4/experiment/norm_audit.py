"""This project — Step 1+2: per-family normalization architecture audit + patch-site validation.

For each model family this script:

  STEP 1 (architecture audit):
    - lists the decoder block's submodules and every *norm* module it carries
      (input_layernorm, post_attention_layernorm, pre/post_feedforward_layernorm,
       q_norm/k_norm, final norm), plus residual scaling flags;
    - classifies the block as pre-norm / sandwich-norm / pure-post-norm by inspecting
      the ACTUAL forward source (inspect.getsource) for the order of norm vs residual add.

  STEP 2 (patch-site validation):
    - runs one real prompt with output_hidden_states=True AND a forward_pre_hook on
      model.model.layers[L] that records the tensor actually fed to the block;
    - asserts output_hidden_states[L] == recorded pre-hook input (max abs diff),
      i.e. that the this method patch site ("replace layer-input hidden via pre-hook,
      compare to hidden_states[L]") is the SAME semantic object for this family;
    - reports dtype/device/shape so clean<->scrub patching is alignment-safe.

A family is law-bearing-eligible only if STEP 2 passes (max abs diff ~ 0).
"""
from __future__ import annotations

import argparse
import inspect
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import torch

import custom_experiment as ce


NORM_NAME_HINTS = (
    "layernorm", "layer_norm", "rmsnorm", "rms_norm", "norm", "ln_", "_ln",
)


def resolve_decoder(model):
    """Return (base_module_with_layers, layers_modulelist), robust to multimodal
    wrappers (e.g. Gemma3ForConditionalGeneration nests the text model at
    model.language_model.layers; a naive model.model.layers resolves to the
    vision tower). We search the canonical text-decoder paths in order."""
    import torch.nn as nn
    candidates = [
        ("model", "layers"),
        ("model.language_model", "layers"),
        ("model.text_model", "layers"),
        ("language_model.model", "layers"),
        ("transformer", "h"),
    ]
    def _get(root, path):
        cur = root
        for p in path.split("."):
            if not hasattr(cur, p):
                return None
            cur = getattr(cur, p)
        return cur
    for base_path, layers_attr in candidates:
        base = _get(model, base_path)
        if base is None:
            continue
        layers = getattr(base, layers_attr, None)
        # must be a real decoder stack of TransformerDecoder blocks, not the vision tower
        if isinstance(layers, nn.ModuleList) and len(layers) > 0 and hasattr(layers[0], "self_attn"):
            return base, layers
    raise AttributeError(f"Could not resolve text decoder layers for {type(model).__name__}")


def list_norm_modules(block: torch.nn.Module) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for name, mod in block.named_modules():
        if name == "":
            continue
        low = name.lower()
        if any(h in low for h in NORM_NAME_HINTS) and "." not in name:
            out[name] = type(mod).__name__
    # also catch nested qk norms one level deep (self_attn.q_norm etc.)
    for name, mod in block.named_modules():
        low = name.lower()
        if name.count(".") == 1 and any(h in low for h in ("q_norm", "k_norm", "qk_layernorm", "q_layernorm", "k_layernorm")):
            out[name] = type(mod).__name__
    return out


def classify_norm_placement(block: torch.nn.Module) -> Dict[str, Any]:
    """Inspect the block.forward source to decide pre / sandwich / post norm."""
    try:
        src = inspect.getsource(type(block).forward)
    except (OSError, TypeError):
        src = ""
    info: Dict[str, Any] = {"forward_available": bool(src)}
    s = src.replace(" ", "").lower()
    # heuristics on the canonical HF decoder-layer patterns
    has_input_ln = "input_layernorm" in s
    has_post_attn_ln = "post_attention_layernorm" in s
    has_pre_ff_ln = "pre_feedforward_layernorm" in s
    has_post_ff_ln = "post_feedforward_layernorm" in s
    info.update({
        "uses_input_layernorm": has_input_ln,
        "uses_post_attention_layernorm": has_post_attn_ln,
        "uses_pre_feedforward_layernorm": has_pre_ff_ln,
        "uses_post_feedforward_layernorm": has_post_ff_ln,
    })
    # Determine placement style
    # sandwich (gemma2/3): both pre_feedforward_layernorm AND post_feedforward_layernorm
    # pure post-norm (olmo2): post_attention_layernorm applied to attn OUTPUT before residual add,
    #   and post_feedforward_layernorm to mlp OUTPUT before residual add, NO input_layernorm before attn
    # pre-norm (llama/qwen/mistral): input_layernorm before attn, post_attention_layernorm before mlp
    if has_pre_ff_ln and has_post_ff_ln:
        style = "sandwich_norm"
    elif not has_input_ln and (has_post_attn_ln or has_post_ff_ln):
        style = "pure_post_norm"
    elif has_input_ln and has_post_attn_ln:
        style = "pre_norm"
    else:
        style = "unknown"
    info["norm_style"] = style
    # Detect where post_attention_layernorm sits relative to residual add (post vs pre)
    # In OLMo2: hidden = residual + post_attention_layernorm(attn_out)
    # In Llama: hidden = post_attention_layernorm(residual); mlp(hidden)
    m = re.search(r"post_attention_layernorm\([^)]*\)", src)
    info["post_attn_ln_applied_to"] = (
        "attn_output_before_residual_add" if style == "pure_post_norm"
        else ("residual_before_mlp" if has_post_attn_ln else "n/a")
    )
    return info


def step1_architecture_audit(model, model_key: str) -> Dict[str, Any]:
    base, layers = resolve_decoder(model)
    block = layers[len(layers) // 2]
    norms = list_norm_modules(block)
    placement = classify_norm_placement(block)
    # final norm
    final_norm = None
    for cand in ("norm", "final_layernorm", "ln_f"):
        if hasattr(base, cand):
            final_norm = f"{cand}:{type(getattr(base, cand)).__name__}"
            break
    # residual scaling / embedding scaling (gemma multiplies embeddings by sqrt(d))
    cfg = model.config
    block_submodules = [n for n, _ in block.named_children()]
    return {
        "model_key": model_key,
        "model_type": getattr(cfg, "model_type", ""),
        "num_layers": len(layers),
        "hidden_size": getattr(cfg, "hidden_size", None),
        "block_submodules": block_submodules,
        "block_norm_modules": norms,
        "final_norm": final_norm,
        "norm_placement": placement,
        "has_qk_norm": any("q_norm" in n or "k_norm" in n or "layernorm" in n.lower()
                           for n in norms if "norm" in n.lower() and ("q_" in n or "k_" in n)),
    }


def step2_patch_site_validation(model, tokenizer, model_key: str) -> Dict[str, Any]:
    """Confirm output_hidden_states[L] equals the tensor fed into block L (pre-hook input)."""
    base, layers = resolve_decoder(model)
    L = len(layers) // 2
    device = ce.model_input_device(model)

    text = "Use the records exactly and answer with one label only.\nFINAL_LABEL="
    enc = tokenizer(text, return_tensors="pt").to(device)

    captured: Dict[str, Any] = {}

    def pre_hook(module, args, kwargs):
        h = args[0] if args else kwargs.get("hidden_states")
        captured["pre_input"] = h.detach().float().cpu()
        return None

    handle = layers[L].register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True, use_cache=False, return_dict=True)
    finally:
        handle.remove()

    hs = out.hidden_states[L][0].detach().float().cpu()  # hidden_states[L] = input to block L
    pre = captured["pre_input"][0]
    if hs.shape != pre.shape:
        return {"model_key": model_key, "patch_site_valid": False,
                "reason": f"shape mismatch hs={tuple(hs.shape)} pre={tuple(pre.shape)}"}
    max_abs = float((hs - pre).abs().max())
    mean_abs = float((hs - pre).abs().mean())
    scale = float(pre.abs().mean()) + 1e-9
    rel = max_abs / scale
    valid = rel < 1e-3
    # also check the LAST hidden state vs final-norm input convention (informational)
    return {
        "model_key": model_key,
        "patch_layer_index": L,
        "hidden_states_dtype": str(out.hidden_states[L].dtype),
        "hidden_states_device": str(out.hidden_states[L].device),
        "pre_hook_input_shape": list(pre.shape),
        "max_abs_diff_hs_vs_prehook": max_abs,
        "mean_abs_diff": mean_abs,
        "relative_diff": rel,
        "patch_site_valid": bool(valid),
        "interpretation": (
            "hidden_states[L] IS the block-L input (this method pre-hook patch site is consistent)"
            if valid else
            "hidden_states[L] != block-L pre-hook input — this method patch site is NOT the same object; "
            "family must not enter the law-bearing panel under the current protocol"
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model-keys", nargs="+", required=True)
    ap.add_argument("--out", default="custom_outputs/norm_audit.json")
    args = ap.parse_args()
    workspace = Path(args.workspace).resolve()

    results: List[Dict[str, Any]] = []
    for mk in args.model_keys:
        spec = ce.MODEL_SPECS[mk]
        print(f"\n########## {mk} ({spec['model_id']}) ##########", flush=True)
        model, tokenizer = ce.load_model_and_tokenizer(str(spec["model_id"]))
        try:
            a = step1_architecture_audit(model, mk)
            v = step2_patch_site_validation(model, tokenizer, mk)
        finally:
            del model, tokenizer
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print("  [step1] norm_style =", a["norm_placement"]["norm_style"],
              "| norms:", list(a["block_norm_modules"].keys()))
        print("  [step1] uses_post_feedforward_layernorm =",
              a["norm_placement"]["uses_post_feedforward_layernorm"],
              "| uses_input_layernorm =", a["norm_placement"]["uses_input_layernorm"])
        print(f"  [step2] max_abs_diff(hs[L] vs pre-hook input) = {v['max_abs_diff_hs_vs_prehook']:.3e} "
              f"(rel {v['relative_diff']:.3e}) -> patch_site_valid = {v['patch_site_valid']}")
        results.append({"architecture": a, "patch_site_validation": v})

    out_path = workspace / args.out
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out_path}")
    print("\n=== SUMMARY ===")
    for r in results:
        a, v = r["architecture"], r["patch_site_validation"]
        print(f"  {a['model_key']:18s} type={a['model_type']:9s} style={a['norm_placement']['norm_style']:15s} "
              f"post_ff_ln={int(a['norm_placement']['uses_post_feedforward_layernorm'])} "
              f"patch_site_valid={v['patch_site_valid']}")


if __name__ == "__main__":
    main()
