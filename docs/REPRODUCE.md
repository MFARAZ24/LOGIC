# Reproducing LOGIC

Run all commands from the repository root.

## Setup details

| Group | Scenarios | Families | Package |
|---|---|---|---|
| General controlled selection | 96 | explicit single, paraphrased functional, multi-change, same-entity distractor | `benchmark/v26/intent_comprehensive/` (pipeline 2.6.0, seed 2609) |
| Safety abstention | 24 | ambiguous, conflicting, underspecified, unmatched (6 each) | same package as above (120 scenarios total) |
| Targeted semantic challenges | 48 | exact alias, functional paraphrase, relational paraphrase, semantic multi-change (12 each) | `benchmark/final/intent_semantic_extension/` (pipeline 2.7.0, seed 2709) |
| **Total** | **168** | 144 answerable + 24 abstention | |

Candidate inventories hold 4, 16 or 64 changes. Graph replay uses graphs of about 1K, 10K and 100K nodes with depth limit 3.
Models: Qwen2.5-7B (`qwen2.5:7b`), Llama3.1-8B (`llama3.1:8b`) and Mistral-7B (`mistral:7b`) via Ollama, temperature 0,
32,768-token context, 300-token output. 3 models x 168 scenarios = 504 frozen predictions.

Each package stores model-visible inputs (`model_inputs.jsonl`), oracle references (`oracle_reference.jsonl`)
and graph-replay specs separately. Models and the deterministic gate never read the oracle file; it is used only in offline scoring.

The semantic challenges and the post-hoc policies (majority vote, consensus-adaptive gating, evidence-empty abstention,
regime detection) are exploratory. See the paper's Threats to Validity.

## Where the results are

| Item | Location |
|---|---|
| Frozen archive (all results behind the paper's tables and figures) | `artifacts/logic-final-20260922/` |
| Prompt audits | `artifacts/logic-final-20260922/results/{comprehensive,semantic}/impact_*_prompt_audit/` |
| Frozen predictions (504) | `artifacts/logic-final-20260922/results/{comprehensive,semantic}/impact_*_{qwen,llama31,mistral}_predictions/` |
| Scored results | `artifacts/logic-final-20260922/results/{comprehensive,semantic}/impact_*_{qwen,llama31,mistral}_scored/` |
| Exploratory analyses | `artifacts/logic-final-20260922/results/semantic/impact_final_{adaptive_gate,majority_vote,abstention_policy,regime_detection}_analysis/` |
| Statistics (paired bootstrap, exact McNemar, Holm) | `artifacts/logic-final-20260922/results/semantic/impact_final_{statistical_analysis,semantic_family_statistics}/` |
| Token-lexical baseline on the 120 general and safety cases (computed after the freeze, deterministic) | `results/impact_final_token_lexical_general/`, made by `scripts/score_token_lexical_general.py` |
| Slurm scripts, job logs, run commits | `artifacts/logic-final-20260922/{scripts,logs,provenance}/` |
| Checksums | `artifacts/logic-final-20260922/SHA256SUMS.txt`, `FREEZE_MANIFEST.json` |

Apart from `results/impact_final_token_lexical_general/`, everything under `results/` at the repository root is from earlier development versions (v0.3 to v2.5) and is not used in the paper.

## Re-scoring option

Add `--skip-graph-replay` to the comprehensive command to skip the 1K/10K/100K replay.

## Regenerate predictions (needs Ollama and a GPU)

```bash
uv run aeroecad impact-intent-comprehensive-audit
uv run aeroecad impact-intent-comprehensive-predict --model qwen2.5:7b \
  --output-dir results/impact_v26_comprehensive_qwen_predictions \
  --seed 2609 --max-tokens 300 --num-ctx 32768 --timeout 900
uv run aeroecad impact-intent-semantic-audit
uv run aeroecad impact-intent-semantic-predict --model qwen2.5:7b \
  --output-dir results/impact_final_semantic_qwen_predictions \
  --seed 2709 --max-tokens 300 --num-ctx 32768 --timeout 900
```

Repeat with `llama3.1:8b` and `mistral:7b`. Runs are resumable. Regenerated predictions can differ from the frozen
ones because of model and runtime versions; the paper's numbers come from the frozen files.

## Tests

```bash
uv run python -m pytest tests -q
```

