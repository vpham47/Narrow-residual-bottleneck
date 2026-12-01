"""This project — Step 3: norm-aware canonical-site adapter.

Exposes, per family, a small set of canonical intervention sites at a given block L,
each as a (capture_hook, patch_hook) pair operating on the SAME semantic object across
pre-norm / sandwich-norm / pure-post-norm geometries:

  - block_input_residual         : the inter-block residual entering block L
                                   (== output_hidden_states[L]; norm-invariant; this method current site)
  - attention_input              : the tensor attention actually reads
                                   (input_layernorm(resid) for pre/sandwich; raw resid for OLMo pure-post)
  - mlp_input                    : the tensor the MLP actually reads
                                   (post_attention_layernorm(resid) for Qwen/Gemma-ish;
                                    pre_feedforward_layernorm(...) for Gemma2; mlp input for OLMo)
  - mlp_write_after_norm         : the MLP contribution ACTUALLY ADDED to the residual
                                   (post_feedforward_layernorm(mlp(...)) for Gemma2/OLMo2;
                                    mlp(...) for Qwen) -- the norm-aware write site (fixes the an earlier probe-style bug)
  - post_attention_write_after_norm : the attention contribution ACTUALLY ADDED to the residual
                                   (post_attention_layernorm(attn(...)) for OLMo2; attn(...) for Qwen/Gemma)

Implementation strategy: instead of fragile per-family forward rewrites, we attach hooks
to the actual submodules (input_layernorm, post_attention_layernorm, mlp,
post_feedforward_layernorm, self_attn) and identify the canonical site with the OUTPUT of
the specific submodule that the block's forward adds to the residual. This is verified
against the block forward source in norm_audit.py / inspect.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn


@dataclass
class SiteSpec:
    name: str
    submodule: str          # dotted submodule under the block whose OUTPUT is this site
    available: bool
    note: str = ""


def _has(block: nn.Module, name: str) -> bool:
    cur = block
    for part in name.split("."):
        if not hasattr(cur, part):
            return False
        cur = getattr(cur, part)
    return True


def _get(block: nn.Module, name: str) -> nn.Module:
    cur = block
    for part in name.split("."):
        cur = getattr(cur, part)
    return cur


def canonical_sites(block: nn.Module, model_type: str) -> Dict[str, SiteSpec]:
    """Map canonical site -> the submodule whose forward-output is that site, per family.

    For 'block_input_residual' there is no single submodule (it is the block input);
    it is handled specially by a forward_pre_hook on the block itself.
    """
    mt = model_type
    sites: Dict[str, SiteSpec] = {}
    # block input residual: special (pre-hook on the block)
    sites["block_input_residual"] = SiteSpec("block_input_residual", "<block_pre>", True,
                                             "inter-block residual; norm-invariant (this method current)")

    if mt in ("qwen2", "llama", "mistral", "ministral", "granite", "qwen3"):
        sites["attention_input"] = SiteSpec("attention_input", "input_layernorm", _has(block, "input_layernorm"))
        sites["mlp_input"] = SiteSpec("mlp_input", "post_attention_layernorm", _has(block, "post_attention_layernorm"))
        sites["mlp_write_after_norm"] = SiteSpec("mlp_write_after_norm", "mlp", _has(block, "mlp"),
                                                 "pre-norm family: MLP output IS the residual write (no post-ff norm)")
        sites["post_attention_write_after_norm"] = SiteSpec(
            "post_attention_write_after_norm", "self_attn", _has(block, "self_attn"),
            "pre-norm: attn output IS the residual write")
    elif mt in ("gemma2", "gemma"):
        sites["attention_input"] = SiteSpec("attention_input", "input_layernorm", _has(block, "input_layernorm"))
        sites["mlp_input"] = SiteSpec("mlp_input", "pre_feedforward_layernorm", _has(block, "pre_feedforward_layernorm"))
        sites["mlp_write_after_norm"] = SiteSpec(
            "mlp_write_after_norm", "post_feedforward_layernorm", _has(block, "post_feedforward_layernorm"),
            "sandwich: residual write = post_feedforward_layernorm(mlp(...)) -- the an earlier probe fix")
        sites["post_attention_write_after_norm"] = SiteSpec(
            "post_attention_write_after_norm", "post_attention_layernorm", _has(block, "post_attention_layernorm"),
            "sandwich: residual write = post_attention_layernorm(attn(...))")
    elif mt in ("gemma3", "gemma3_text"):
        sites["attention_input"] = SiteSpec("attention_input", "input_layernorm", _has(block, "input_layernorm"))
        sites["mlp_input"] = SiteSpec("mlp_input", "pre_feedforward_layernorm", _has(block, "pre_feedforward_layernorm"))
        sites["mlp_write_after_norm"] = SiteSpec(
            "mlp_write_after_norm", "post_feedforward_layernorm", _has(block, "post_feedforward_layernorm"),
            "gemma3 sandwich")
        sites["post_attention_write_after_norm"] = SiteSpec(
            "post_attention_write_after_norm", "post_attention_layernorm", _has(block, "post_attention_layernorm"))
    elif mt == "olmo2":
        # pure post-norm: NO input_layernorm; attn reads raw residual
        sites["attention_input"] = SiteSpec("attention_input", "<block_pre>", True,
                                            "OLMo2 pure-post: attn reads the raw block-input residual")
        sites["mlp_input"] = SiteSpec("mlp_input", "<mlp_pre>", True,
                                      "OLMo2: mlp reads (residual after attn write)")
        sites["mlp_write_after_norm"] = SiteSpec(
            "mlp_write_after_norm", "post_feedforward_layernorm", _has(block, "post_feedforward_layernorm"),
            "pure-post: residual write = post_feedforward_layernorm(mlp(...)) -- norm-aware")
        sites["post_attention_write_after_norm"] = SiteSpec(
            "post_attention_write_after_norm", "post_attention_layernorm", _has(block, "post_attention_layernorm"),
            "pure-post: residual write = post_attention_layernorm(attn(...))")
    else:
        # generic fallback: residual + (input_ln / post_attn_ln / mlp)
        sites["attention_input"] = SiteSpec("attention_input", "input_layernorm", _has(block, "input_layernorm"))
        sites["mlp_input"] = SiteSpec("mlp_input", "post_attention_layernorm", _has(block, "post_attention_layernorm"))
        sites["mlp_write_after_norm"] = SiteSpec("mlp_write_after_norm", "mlp", _has(block, "mlp"))
        sites["post_attention_write_after_norm"] = SiteSpec("post_attention_write_after_norm", "self_attn", _has(block, "self_attn"))
    return sites


class SiteHookManager:
    """Capture or patch the OUTPUT of a canonical site submodule at block L."""

    def __init__(self, block: nn.Module, model_type: str):
        self.block = block
        self.model_type = model_type
        self.sites = canonical_sites(block, model_type)

    # ---- capture: returns [seq, d] cpu float for the requested site ----
    def capture(self, model, run_forward: Callable[[], object], site: str) -> torch.Tensor:
        spec = self.sites[site]
        store: Dict[str, torch.Tensor] = {}
        handles = []
        if spec.submodule == "<block_pre>":
            def preh(module, args, kwargs):
                h = args[0] if args else kwargs.get("hidden_states")
                store["v"] = h.detach().float().cpu()[0]
                return None
            handles.append(self.block.register_forward_pre_hook(preh, with_kwargs=True))
        elif spec.submodule == "<mlp_pre>":
            mlp = _get(self.block, "mlp")
            def preh(module, args, kwargs):
                h = args[0] if args else kwargs.get("hidden_states")
                store["v"] = h.detach().float().cpu()[0]
                return None
            handles.append(mlp.register_forward_pre_hook(preh, with_kwargs=True))
        else:
            mod = _get(self.block, spec.submodule)
            def fh(module, args, output):
                out = output[0] if isinstance(output, tuple) else output
                store["v"] = out.detach().float().cpu()[0]
            handles.append(mod.register_forward_hook(fh))
        try:
            run_forward()
        finally:
            for h in handles:
                h.remove()
        return store["v"]

    # ---- patch: replace site OUTPUT at given positions with source values, run, return logits-fn ----
    def make_patch_handles(self, site: str, positions: List[int], source_vals: torch.Tensor,
                           prompt_len: int, device, dtype) -> List:
        spec = self.sites[site]
        src = source_vals[positions, :].to(device=device)
        state = {"done": False}
        handles = []

        def _apply(tensor):
            patched = tensor.clone()
            patched[0, positions, :] = src.to(dtype=patched.dtype)
            return patched

        if spec.submodule in ("<block_pre>", "<mlp_pre>"):
            target = self.block if spec.submodule == "<block_pre>" else _get(self.block, "mlp")
            def preh(module, args, kwargs):
                if state["done"]:
                    return None
                h = args[0] if args else kwargs.get("hidden_states")
                if not torch.is_tensor(h) or h.ndim != 3 or int(h.shape[1]) != prompt_len:
                    return None
                newh = _apply(h)
                state["done"] = True
                if args:
                    return (newh, *args[1:]), kwargs
                kwargs = dict(kwargs); kwargs["hidden_states"] = newh
                return args, kwargs
            handles.append(target.register_forward_pre_hook(preh, with_kwargs=True))
        else:
            mod = _get(self.block, spec.submodule)
            def fh(module, args, output):
                if state["done"]:
                    return None
                is_tuple = isinstance(output, tuple)
                out = output[0] if is_tuple else output
                if not torch.is_tensor(out) or out.ndim != 3 or int(out.shape[1]) != prompt_len:
                    return None
                newout = _apply(out)
                state["done"] = True
                if is_tuple:
                    return (newout, *output[1:])
                return newout
            handles.append(mod.register_forward_hook(fh))
        return handles
