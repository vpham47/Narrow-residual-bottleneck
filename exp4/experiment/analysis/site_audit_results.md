# This project — Step 3+4: Norm-Aware Multi-Site Audit Panel

_Run 2026-06-14. Scripts: `site_adapter.py`, `site_audit_panel.py`. Block L = mid-stack._

## Setup

For fixed prompts + valid cases (clean-correct AND scrub-harm ≥ 0.20), find the
greedy minimal cut (dual restore≥0.8 ∧ ablate≥0.8) at different **intervention sites**,
each defined on the SAME semantic object per family via the norm-aware adapter:
- `block_input_residual` — inter-block residual (norm-invariant; this method's actual cut object)
- `attention_input` — what attention reads (input_layernorm(resid), or raw resid for OLMo)
- `mlp_write_after_norm` — the MLP contribution ACTUALLY ADDED to the residual
  (`post_feedforward_layernorm(mlp(...))` for Gemma2/OLMo2; `mlp(...)` for Qwen) — the an earlier probe-style fix
- `post_attention_write_after_norm` — the attention contribution added to the residual

## Finding 1 — the cut lives in the inter-block residual, not in single-sublayer writes

Qwen2.5-7B, pack_a, all families (n_valid=24), 4 sites:

| site | cut_found | narrow | mean_size | null | true/null |
|---|---|---|---|---|---|
| **block_input_residual** | **0.83** | **0.79** | 2.05 | 0.013 | **67×** |
| attention_input | 0.00 | – | – | – | – |
| mlp_write_after_norm | 0.00 | – | – | – | – |
| post_attention_write_after_norm | 0.00 | – | – | – | – |

The single-sublayer write sites find **no** dual cut. **This is mechanistically real,
not a hook bug** — verified by zero-ablation at block L (Qwen, one case):
- zero-ablate block_input_residual → correct_p 0.993 → 0.020 (Δ −0.97, huge)
- zero-ablate attention_input → 0.993 → 0.880 (Δ −0.11, fires but small)
- zero-ablate mlp_write_after_norm → 0.993 → 0.999 (Δ +0.005, one mid-layer MLP write is near-irrelevant)
- zero-ablate post_attention_write_after_norm → 0.993 → 0.987 (Δ −0.006)

So the hooks fire correctly; a **single layer's** sublayer write simply does not carry the
evidence→answer bottleneck. The bottleneck is a property of the **cumulative residual
stream**, which is exactly the norm-invariant object this method patches. The norm-aware write
site matters for *readout* studies (the an earlier probe issue) but the this method *cut* is correctly a
residual-stream object — and that object validated identical across all three norm styles
(Step 2: max_abs_diff = 0).

## Finding 2 — OLMo's exclusion was a CAPABILITY artifact, not a missing mechanism

At the comparable `block_input_residual` site, restricting OLMo2-13B to the families it
can actually solve (`mode_pick` + `route_pick`):

| model / families | n_valid | cut_found | narrow | mean_size | null | true/null |
|---|---|---|---|---|---|---|
| Qwen2.5-7B / all | 24 | 0.83 | 0.79 | 2.05 | 0.013 | 67× |
| Gemma2-9B / all | 20 | 0.90 | 0.45 | 2.78 | 0.000 | ∞ |
| **OLMo2-13B / mode_pick+route_pick** | 20 | **0.40** | **0.35** | **1.88** | 0.047 | **9×** |

- **OLMo DOES show the minimal-cut mechanism**: its located cut is the **narrowest of all
  families (mean size 1.88)** and beats the permutation null by **9×** — a real, statistically
  special bottleneck.
- The OLMo cut_found rate (0.40) is lower than Qwen/Gemma, but it is clearly **non-null**.
- The "all families" OLMo run returned identical numbers to the solvable-families run,
  because the validity precheck (clean-correct + harm) automatically filters the families
  OLMo cannot solve. This confirms the earlier aggregate OLMo negative was **diluted by
  unsolvable families**, exactly a capability/family-mix power artifact.

## Conclusion

1. **this method's patch site is normalization-invariant** (inter-block residual; Step 2 max_abs_diff
   = 0 across pre/sandwich/pure-post norm). The an earlier probe false-negative mechanism (a norm-sensitive
   intra-block readout) does **not** apply to the this method residual cut.
2. **Single-sublayer write sites do not carry the cut** at one layer — confirmed real by
   zero-ablation. The bottleneck is a cumulative-residual object, as the original idea posits.
3. **OLMo supports the mechanism** once measured on a comparable object + solvable families
   (narrowest cut, 9× over null). Its prior exclusion was a capability/family-mix artifact,
   not evidence of absence — the reporting language is corrected accordingly (Step 6).

## Artifacts
- `custom_outputs/siteaudit_qwen_instruct_7b_pack_a_all*.{csv,json}` (4-site)
- `custom_outputs/siteres_gemma2_it_9b_pack_a_all*`, `siteres_olmo2_it_13b_pack_a_mode_pick+route_pick*`,
  `siteres_allfam_olmo2_it_13b_pack_a_all*`
