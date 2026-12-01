# This project — Extension 3: Downstream-Utility Demo (min-cut targeted editing)

_Run 2026-06-14. Script: `ext3_downstream_utility.py`. Qwen2.5-7B, pack_a, 3 routing
families, 24 valid steering cases, layer=half._

## What this demonstrates (idea implication (e))

Turns the minimal-cut measurement into a capability: if the narrow neck is the real
evidence→answer bottleneck, then **editing/patching/failure-localization should target it**
and be more efficient than acting on broad or importance-ranked token sets.

Test = answer-breaking by residual injection. For a valid clean case (answer A), inject the
scrubbed-counterfactual residual at layer L into the clean prompt, at three **same-size**
position sets, and measure whether the model's answer A is destroyed:
- **min-cut** positions (the located neck),
- **top-importance** positions (same #, ranked by |clean−scrub| residual norm),
- **random** positions (same #, random relevant).

## Result

| edit (same #positions; mean 3.75 of 16 relevant) | break-answer rate | pA drop (graded) |
|---|---|---|
| **min-cut** | **1.00** | **0.993** |
| top-importance | 0.92 | 0.959 |
| random | 0.29 | 0.306 |

## Interpretation

- **The min-cut is the efficient edit target.** Patching only the ~3.75 min-cut positions
  breaks the answer **100%** of the time and removes 0.99 of the answer probability, vs a
  same-size **random** relevant set that breaks it only **29%** (pA drop 0.31) — a **≈3.4×
  efficiency gain** at identical edit budget.
- **It also edges out the top-importance set** (1.00 vs 0.92 break; 0.993 vs 0.959 pA drop):
  importance ranking is a good heuristic but the dual-cut search finds a strictly more
  reliable target. The gap is modest here because at ~3.75 positions the top-importance and
  min-cut sets overlap heavily; the gap to random is the headline.

This instantiates the idea's practical payoff: **for targeted editing / robust patching /
failure localization, act on the narrow causal neck, not on broad evidence token sets** —
the neck delivers the full causal effect at a fraction of the edit budget.

## Honest scope

- Demonstrated on Qwen2.5-7B, synthetic benchmark, single layer; this is a proof-of-utility,
  not a deployed editing method.
- The min-cut-vs-top-importance gap is small at this cut size; the decisive, large gap is
  min-cut vs random (3.4×). Reported as such.
- "Break the answer" (severing) is the cleanest utility metric here; a full A→specific-B
  steering demo would need a residual edit that lands on a chosen target label (the naive
  scrubbed-residual inject lands off-target), left as future work.

## Artifacts
- `custom_outputs/ext3_qwen_instruct_7b_pack_a.csv`, `..._summary.json`
- `ext3_downstream_utility.py`
