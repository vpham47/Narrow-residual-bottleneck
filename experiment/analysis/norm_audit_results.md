# This project — Step 1+2: Normalization Architecture Audit + Patch-Site Validation

_Run 2026-06-14. Script: `norm_audit.py`. Output: `custom_outputs/norm_audit.json`._

## Motivation

Concern (well-founded, from the Direction 72 precedent): a normalization-unaware
residual patch could make the same code measure *different objects* across families,
turning a real mechanism into a false negative — as happened in an earlier probe where Gemma's raw
MLP-output readout missed `post_feedforward_layernorm`. Before treating OLMo's this method
exclusion as a real negative, audit whether this method's patch site is normalization-consistent.

## Step 1 — Architecture audit

| Family | model_type | norm style | block norm modules | post_ff_ln | input_ln |
|---|---|---|---|---|---|
| Qwen2.5-7B | qwen2 | **pre_norm** | input_layernorm, post_attention_layernorm | no | yes |
| Gemma2-9B | gemma2 | **sandwich_norm** | input_ln, post_attention_ln, pre_feedforward_ln, post_feedforward_ln | yes | yes |
| OLMo2-7B | olmo2 | **pure_post_norm** | post_attention_layernorm, post_feedforward_layernorm, q_norm, k_norm | yes | **no** |

Confirmed three genuinely different normalization geometries:
- **Qwen2.5 (pre-norm):** `h += attn(input_layernorm(h)); h += mlp(post_attention_layernorm(h))`.
- **Gemma2 (sandwich):** norms both before AND after each sublayer, incl.
  `post_feedforward_layernorm` on the MLP output before the residual add.
- **OLMo2 (pure post-norm):** NO input_layernorm before attention; norm applied to the
  sublayer OUTPUT before the residual add (`h += post_attention_layernorm(attn(h))`,
  `h += post_feedforward_layernorm(mlp(h))`), plus QK-norm inside attention.

## Step 2 — Patch-site validation (the decisive check)

this method patches the **inter-block residual stream**: it reads `output_hidden_states[L]` and,
via a `forward_pre_hook` on `model.model.layers[L]`, replaces the tensor fed into block L.
Validation asks: is `output_hidden_states[L]` the *same object* as the block-L pre-hook
input, for each norm style?

| Family | max_abs_diff(hs[L] vs pre-hook input) | relative | patch_site_valid |
|---|---|---|---|
| Qwen2.5-7B | 0.000e+00 | 0.0 | ✓ |
| Gemma2-9B | 0.000e+00 | 0.0 | ✓ |
| OLMo2-7B | 0.000e+00 | 0.0 | ✓ |

**Result: the this method patch site is normalization-INVARIANT and identical across all three
norm styles.** `output_hidden_states[L]` is exactly the inter-block residual entering
block L regardless of pre/sandwich/pure-post norm.

## Why the an earlier probe problem does NOT transfer to this method (at the residual level)

- **an earlier probe measured an INTRA-block site** (raw MLP output), which lives *before* the
  family-specific output norm → omitting `post_feedforward_layernorm` changed the object
  → false negative on Gemma. Norm-sensitive.
- **this method measures the INTER-block residual** (`hidden_states[L]`), which is *after* all of
  block L−1's norms and residual adds and is the canonical, family-agnostic residual
  stream. Norm-invariant. The patch site is the same semantic object for Qwen (pre),
  Gemma (sandwich), and OLMo (pure-post).

## Implication for OLMo's exclusion

OLMo's this method exclusion is therefore **NOT** a residual-patch-site mis-specification. Two
hypotheses remain for why OLMo looked weak, tested in Steps 4–5:

1. **Capability/family-mix artifact (most likely).** Phase-3 diagnostic showed OLMo2-13B
   solves `mode_pick`/`route_pick` at ~1.0 accuracy but fails `claim_verify`/`tool_mode_pick`;
   the aggregate clean_acc 0.23–0.35 mixed solvable and unsolvable families. Restricting to
   the families OLMo *can* do may recover the cut signal. → Step 4.
2. **Write-site sensitivity.** Even if the residual cut is norm-invariant, an MLP/attention
   **write-site** cut (`raw_mlp_output` vs `post_feedforward_layernorm(raw_mlp_output)`) is
   norm-sensitive and could behave differently on OLMo's pure-post geometry. The norm-aware
   adapter (Step 3) exposes both so we compare apples to apples. → Step 4.

## Reporting-language correction (applied)

Until Steps 4–5 finish, this method must NOT say "OLMo does not support the mechanism." Corrected
wording: *"OLMo is excluded / non-comparable under the current protocol — primarily a
capability/family-mix power exclusion (it cannot solve `claim_verify`/`tool_mode_pick` in
this instruction format); its pure-post-norm geometry is handled identically at the
inter-block residual site (patch-site validation max_abs_diff = 0), so the exclusion is not
a residual-patch artifact, but a norm-aware write-site re-test is in progress."*
