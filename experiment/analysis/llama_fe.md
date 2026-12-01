# E2 - Llama 3.x Third Scaling Ladder (1B->3B->8B, within-prompt fixed effect)

Scales available: []B. Missing cells: ['llamaladder_llama32_it_1b_pack_a_cases.csv', 'llamaladder_llama32_it_1b_pack_b_cases.csv', 'llamaladder_llama32_it_3b_pack_a_cases.csv', 'llamaladder_llama32_it_3b_pack_b_cases.csv', 'llamaladder_llama31_it_8b_pack_a_cases.csv', 'llamaladder_llama31_it_8b_pack_b_cases.csv'].

No quantization used anywhere in this ladder (all three checkpoints fit bf16 natively on a single <=48GB GPU) -- unlike the Gemma2-27B cell, this slope has no quantization confound to argue about.

## Within-prompt fixed effect: cut_size ~ log2(scale) + prompt FE

```
{
  "note": "no cells available yet"
}
```

## Naive (NOT confound-free) per-scale mean cut size

_Caveat: report alongside the FE, not instead of it -- see analysis/qwen_ladder_artifact_investigation.md for why the naive cross-scale mean is a known selection-artifact trap at the weak end._

```
{}
```

## Verdict

_Not enough data yet -- run run_e2_llama.sh._
