## E4 — head-level dissociation, per model x pack

| model | family | scale | pack | clean_acc | n_valid | head-cut found | mean k | top-imp-head qualifies | random-head null |
|---|---|---|---|---|---|---|---|---|---|
| qwen_instruct_7b | Qwen2.5 | 7B | pack_a | 1.00 | 30 | 0.57 | 5.06 | 0.12 | 0.000 |
| qwen_instruct_7b | Qwen2.5 | 7B | pack_b | 1.00 | 30 | 0.93 | 5.04 | 0.18 | 0.000 |
| gemma2_it_9b | Gemma2 | 9B | pack_a | 1.00 | 40 | 0.60 | 8.75 | 0.00 | 0.000 |
| gemma2_it_9b | Gemma2 | 9B | pack_b | 0.96 | 40 | 0.62 | 8.56 | 0.04 | 0.000 |
| llama32_it_3b | Llama3.2 | 3B | pack_a | 0.40 | 40 | 0.68 | 5.56 | 0.00 | 0.000 |
| llama32_it_3b | Llama3.2 | 3B | pack_b | 0.41 | 40 | 0.55 | 5.86 | 0.00 | 0.000 |
| qwen3_8b | Qwen3 | 8B | pack_a | 1.00 | 40 | 0.90 | 8.08 | 0.00 | 0.000 |
| qwen3_8b | Qwen3 | 8B | pack_b | 1.00 | 40 | 0.80 | 7.88 | 0.03 | 0.000 |

## E4 — pooled per model (across packs)

| model | family | scale | n_valid | head-cut **found** | top-imp-head **qualifies** | random-head **null** |
|---|---|---|---|---|---|---|
| qwen_instruct_7b | Qwen2.5 | 7B | 60 | 0.75 | 0.16 | 0.000 |
| gemma2_it_9b | Gemma2 | 9B | 80 | 0.61 | 0.02 | 0.000 |
| qwen3_8b | Qwen3 | 8B | 80 | 0.85 | 0.01 | 0.000 |
| llama32_it_3b | Llama3.2 | 3B | 80 | 0.61 | 0.00 | 0.000 |

[ok] wrote ./custom_outputs/ext2e4_consolidated.json
