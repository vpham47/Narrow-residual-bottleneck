# This project — Ext-5 Task-Diversity Results (consolidated)

_16 cells. Multi-hop QA (HotpotQA) + Math (GSM8K). Auto-generated._

| task | family | scale | shard | n | cut_found | narrow | size | pool | null_enlarged | null_ctrl |
|---|---|---|---|---|---|---|---|---|---|---|
| gsm8k | Gemma2 | 9B | shard0 | 30 | 0.53 | 0.53 | 1.69 | 9.4 | 0.130 | 0.000 |
| gsm8k | Gemma2 | 9B | shard1 | 30 | 0.40 | 0.40 | 1.83 | 10.0 | 0.083 | 0.000 |
| gsm8k | Qwen2.5 | 7B | shard0 | 60 | 0.60 | 0.60 | 1.42 | 10.0 | 0.106 | 0.000 |
| gsm8k | Qwen2.5 | 7B | shard1 | 60 | 0.43 | 0.43 | 1.38 | 11.1 | 0.077 | 0.000 |
| gsm8k | Qwen3 | 8B | shard0 | 60 | 0.53 | 0.53 | 1.50 | 9.3 | 0.096 | 0.000 |
| gsm8k | Qwen3 | 8B | shard1 | 60 | 0.35 | 0.35 | 1.33 | 10.6 | 0.083 | 0.000 |
| hotpot | Gemma2 | 9B | shard0 | 60 | 0.60 | 0.58 | 1.25 | 18.6 | 0.046 | 0.000 |
| hotpot | Gemma2 | 9B | shard1 | 60 | 0.50 | 0.47 | 1.47 | 18.8 | 0.028 | 0.000 |
| hotpot | Mistral | 12B | shard0 | 50 | 0.22 | 0.20 | 1.64 | 18.2 | 0.053 | 0.000 |
| hotpot | Mistral | 12B | shard1 | 50 | 0.18 | 0.18 | 1.44 | 18.4 | 0.028 | 0.000 |
| hotpot | OLMo2 | 13B | shard0 | 50 | 0.56 | 0.48 | 1.75 | 18.4 | 0.033 | 0.000 |
| hotpot | OLMo2 | 13B | shard1 | 50 | 0.40 | 0.36 | 1.55 | 18.3 | 0.025 | 0.000 |
| hotpot | Qwen2.5 | 7B | shard0 | 60 | 0.68 | 0.65 | 1.37 | 18.4 | 0.059 | 0.000 |
| hotpot | Qwen2.5 | 7B | shard1 | 60 | 0.75 | 0.67 | 1.49 | 18.9 | 0.031 | 0.000 |
| hotpot | Qwen3 | 8B | shard0 | 56 | 0.54 | 0.48 | 1.50 | 17.8 | 0.050 | 0.000 |
| hotpot | Qwen3 | 8B | shard1 | 56 | 0.50 | 0.43 | 1.71 | 18.7 | 0.033 | 0.000 |

_coverage: tasks=['gsm8k', 'hotpot'], families=['Gemma2', 'Mistral', 'OLMo2', 'Qwen2.5', 'Qwen3'], 852 valid cases total_

**Matrix status: COMPLETE**