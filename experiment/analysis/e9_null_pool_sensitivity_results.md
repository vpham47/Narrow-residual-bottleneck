# E9 - Null-Pool Sensitivity (consolidated re-analysis)

Pure re-analysis of existing `custom_outputs/*.json` + `*.csv` -- no new GPU run for this part. Consolidates pool-composition and pool-size sensitivity that was previously scattered across separate footnotes (`norm_audit`, `ext4b_null_diagnosis`, `ext5nq_longcontext_results`) into one explicit table, per the plan's own framing: "you already corrected this once for real data -- make the reasoning a first-class result rather than a footnote."

## Synthetic benchmark: relevant-only vs all-evidence pool

| cell | family | scale | n_found | mean_pool_size | null_relevant_only | null_all_evidence |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B/a | Qwen2.5 | 1.5 | 22 | 15.8 | 0.0417 | 0.0076 |
| Qwen2.5-1.5B/b | Qwen2.5 | 1.5 | 18 | 15.7 | 0.0046 | 0.0 |
| Qwen2.5-3B/a | Qwen2.5 | 3.0 | 47 | 15.3 | 0.0106 | 0.0 |
| Qwen2.5-3B/b | Qwen2.5 | 3.0 | 41 | 15.6 | 0.0041 | 0.002 |
| Qwen2.5-7B/a | Qwen2.5 | 7.0 | 100 | 15.4 | 0.0175 | 0.0 |
| Qwen2.5-7B/b | Qwen2.5 | 7.0 | 100 | 15.4 | 0.0183 | 0.0017 |
| Qwen2.5-14B/a | Qwen2.5 | 14.0 | 60 | 15.7 | 0.0 | 0.0 |
| Qwen2.5-14B/b | Qwen2.5 | 14.0 | 60 | 15.8 | 0.025 | 0.005 |
| Gemma2-9B/a | Gemma2 | 9.0 | 56 | 18.0 | 0.0 | 0.0 |
| Qwen3-8B/a | Qwen3 | 8.0 | 24 | 16.0 | 0.0 | 0.0 |
| Mistral-7B/a | Mistral | 7.0 | 11 | 19.0 | 0.0 | 0.0 |
| Llama3.2-3B/a | Llama3.2 | 3.0 | 1 | 15.0 | 0.0 | 0.0 |
| Gemma3-4B/a | Gemma3 | 4.0 | 3 | 18.0 | 0.0 | 0.0 |

## Real data: enlarged-pool vs control-only pool, + pool size

| task | model_key | shard | n_valid | cut_found_rate | mean_pool_size | null_enlarged | null_control_only |
|---|---|---|---|---|---|---|---|
| GSM8K (math) | qwen3_8b | shard0 | 60 | 0.5333333333333333 | 9.266666666666667 | 0.09635416666666666 | 0.0 |
| GSM8K (math) | gemma2_it_9b | shard0 | 30 | 0.5333333333333333 | 9.366666666666667 | 0.13020833333333331 | 0.0 |
| GSM8K (math) | qwen_instruct_7b | shard0 | 60 | 0.6 | 9.983333333333333 | 0.10648148148148147 | 0.0 |
| GSM8K (math) | gemma2_it_9b | shard1 | 30 | 0.4 | 10.0 | 0.08333333333333333 | 0.0 |
| GSM8K (math) | qwen3_8b | shard1 | 60 | 0.35 | 10.633333333333333 | 0.08333333333333333 | 0.0 |
| GSM8K (math) | qwen_instruct_7b | shard1 | 60 | 0.43333333333333335 | 11.05 | 0.07692307692307693 | 0.0 |
| SQuAD (single-hop) | gemma2_it_9b | shard0 | 80 | 0.5875 | 12.6125 | 0.04609929078014184 | 0.0 |
| SQuAD (single-hop) | qwen_instruct_14b | shard1 | 80 | 0.775 | 13.0625 | 0.09139784946236557 | 0.0 |
| SQuAD (single-hop) | qwen_instruct_14b | shard0 | 80 | 0.8 | 13.0875 | 0.08854166666666667 | 0.0 |
| SQuAD (single-hop) | qwen_instruct_7b | shard1 | 80 | 0.8375 | 13.2625 | 0.10074626865671642 | 0.0 |
| SQuAD (single-hop) | qwen_instruct_7b | shard0 | 80 | 0.9125 | 13.4625 | 0.0776255707762557 | 0.0 |
| SQuAD (single-hop) | gemma2_it_9b | shard1 | 80 | 0.5625 | 13.475 | 0.07592592592592592 | 0.0 |
| HotpotQA (multi-hop) | qwen3_8b | shard0 | 56 | 0.5357142857142857 | 17.821428571428573 | 0.049999999999999996 | 0.0 |
| HotpotQA (multi-hop) | mistral_nemo_it | shard0 | 50 | 0.22 | 18.24 | 0.053030303030303025 | 0.0 |
| HotpotQA (multi-hop) | olmo2_it_13b | shard1 | 50 | 0.4 | 18.28 | 0.025 | 0.0 |
| HotpotQA (multi-hop) | qwen_instruct_7b | shard0 | 60 | 0.6833333333333333 | 18.433333333333334 | 0.058943089430894303 | 0.0 |
| HotpotQA (multi-hop) | olmo2_it_13b | shard0 | 50 | 0.56 | 18.44 | 0.03273809523809524 | 0.0 |
| HotpotQA (multi-hop) | mistral_nemo_it | shard1 | 50 | 0.18 | 18.44 | 0.027777777777777776 | 0.0 |
| HotpotQA (multi-hop) | gemma2_it_9b | shard0 | 60 | 0.6 | 18.583333333333332 | 0.0462962962962963 | 0.0 |
| HotpotQA (multi-hop) | qwen3_8b | shard1 | 56 | 0.5 | 18.696428571428573 | 0.03273809523809524 | 0.0 |
| HotpotQA (multi-hop) | gemma2_it_9b | shard1 | 60 | 0.5 | 18.8 | 0.02777777777777778 | 0.0 |
| HotpotQA (multi-hop) | qwen_instruct_7b | shard1 | 60 | 0.75 | 18.85 | 0.03148148148148148 | 0.0 |
| NQ-long (long-context, large pool) | qwen_instruct_7b | shard0 | 40 | 0.875 | 98.8 | 0.0047619047619047615 | 0.0 |
| NQ-long (long-context, large pool) | gemma2_it_9b | shard0 | 40 | 0.75 | 98.825 | 0.005555555555555555 | 0.0 |

## Verdicts

- Synthetic benchmark: null_relevant_only ranges 0.0000-0.0417, null_all_evidence ranges 0.0000-0.0076 across 13 cells/families. Pool composition (relevant-only vs all-evidence) shifts the null's absolute level (mean |gap|=0.0081), but both stay far below cut-found rates everywhere -- never close to threatening the cut-beats-null claim.
- Real data, pool SIZE sensitivity: smallest pool (GSM8K (math), ~9 positions) gives null_enlarged=0.0964; largest pool (NQ-long (long-context, large pool), ~99 positions, 10.7x larger) gives null_enlarged=0.0056. Enlarging the pool ~11x does NOT inflate the null back up toward the cut -- if anything it drops further, since a bigger random pool makes it harder to accidentally replicate the cut by chance.
- Real data, control-only pool (never overlapping the actual evidence span): null_control_only = 0.0000 pooled across 24 cells (max 0.0000) -- the strictest null tested anywhere in this repo stays essentially at zero, regardless of task or pool size.

## Open gap

No strict control-only null exists yet for the **synthetic** benchmark (its "all-evidence" pool mixes relevant + distractor positions together; it never isolates distractor-only positions the way the real-data scripts do). That is the one thing this re-analysis could not assemble from existing outputs -- would need a small new GPU experiment to close completely.

