DATASET_MODE: synthetic_primary_plus_external_replication
TOY_DATASET_USED: yes (synthetic benchmark for exact relevant-group alignment)
CLAIM_VALIDATION_DATASET_STATUS: external_replication_complete

CLAIM_VALIDATION_DATASET_RATIONALE:
The synthetic primary benchmark is used for the cut-search cells because the claim depends on
exact knowledge of which prompt groups are truly relevant, exact clean-vs-scrubbed alignment,
and a manageable candidate set for subset-level causal restore/ablate search. The external
replication (below) then confirms the same dual-qualified, null-beating neck on real public
data with controlled corruptions.

EXTERNAL_REPLICATION_DONE (§5d of report.md; analysis/ext5_task_diversity_results.md + ext4c_results.md):
  - SQuAD (single-hop extractive QA) — 6 cells, Qwen2.5-7B/14B + Gemma2-9B
  - HotpotQA distractor (multi-hop QA, 10-paragraph context) — 10 cells, 5 families
    (Qwen2.5-7B, Qwen3-8B, Gemma2-9B, Mistral-12B, OLMo2-13B)
  - GSM8K (math; corrupt a number in the problem) — 6 cells, 3 families
  Total: 852 valid cases, 5 families, 3 task types. Each case = clean prompt + token-aligned
  corrupted prompt (gold evidence span replaced by a length-matched distractor), known
  single-token target, candidate pool of context positions. Permutation null over an enlarged
  pool (all uncontaminated context positions) + a control-only null over pre-corruption tokens.
  RESULT: narrow neck recovers (cut ~1.3-1.8 tokens); control-only null = 0.000 in EVERY cell;
  enlarged-pool null still beaten. → "external data" is SUPPORTED, not pending.

LONG_CONTEXT_LARGE_POOL_DONE (§5d of report.md; analysis/ext5nq_longcontext_results.md):
  - Natural Questions-long — 2 cells, Qwen2.5-7B + Gemma2-9B, 80 valid long-context cases.
  - Gold short-answer spans are placed deep in real Wikipedia documents, yielding a candidate
    pool of ~99 positions (about 5x the HotpotQA/GSM8K pools).
  - RESULT: the neck stays narrow (Qwen2.5-7B mean cut 1.63; Gemma2-9B 1.40), control-only
    null = 0.000, enlarged-pool null ~=0.005-0.006. This closes the small-candidate-pool
    concern: increasing the null pool 5x does not widen the cut or make random same-size
    subsets qualify.

TOTAL_EXTERNAL_STATUS:
  External replication is COMPLETE for the current paper-track claim: 932 valid real-data
  cases across SQuAD, HotpotQA, GSM8K, and Natural Questions-long, 5 real-task families, and
  control-only null = 0.000 in every reported external cell. Remaining external work would be
  hardening / scope expansion, not a blocker for writing.

WHY_QUALITY_WAS_NOT_USED:
The originally-named seed (https://github.com/google-research-datasets/quality) is NOT usable
for this object: the public QuALITY release carries only {article, question, options, answer,
hard} — it has NO supporting-evidence span annotation. The this project object requires knowing
which token group is the true evidence in order to build the controlled corruption and the
restore/ablate cut. Without an evidence span, QuALITY would silently degrade the claim into a
generic importance-analysis exercise (exactly the failure mode the guardrails forbid). We
therefore used evidence-span-bearing datasets (SQuAD/HotpotQA/GSM8K) instead.

LONG_CONTEXT_STRESS_TEST_STATUS:
Closed by the Natural Questions-long run above. QuALITY's long articles would be attractive for
length, but its public schema lacks supporting-evidence spans; NQ-long is the evidence-span-bearing
long-context vehicle used for the completed stress test.

TOY_DATASET_LIMITATIONS:
The synthetic primary benchmark operationalizes the causal graph through late-layer
token-position residual states rather than literal recovered writer units or full path graphs.
The external replication (§5d) addresses the "synthetic only" limitation, including a
long-context / large-candidate-pool stress test; the remaining operationalization refinement
(per-head writer-unit / alpha@W2 edge cut, layer-band cut) is tracked as future work, not a
data-source gap.
