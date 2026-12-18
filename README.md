# LOGIC: An LLM Benchmark for Intent-Grounded Change Impact in Aerospace Electrical Systems

This repository holds the code, benchmark packages and frozen results for the paper

> M. F. Shoaib, M. Qasim, M. A. Shaik, A. A. Mohammed, R. Raisulhaq, and R. Safdar,
> "LOGIC: An LLM Benchmark for Intent-Grounded Change Impact in Aerospace Electrical Systems,"
> in *Proc. IEEE Aerospace Conference*, Big Sky, MT, 2027.

Archived release: **DOI [TODO: Zenodo DOI after the first release]**

LOGIC asks whether a method can pick, from the changes observed between two ECAD revisions,
the subset that an engineering request actually authorizes, or abstain when it cannot. Selected
changes are then propagated deterministically through a typed electrical traceability graph, so
selection errors and propagation errors are measured separately.

All scenarios, identifiers and design values are synthetic. No proprietary aircraft data is included.

## Benchmark at a glance (freeze `logic-final-20260922`)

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

## Verify the frozen artifacts

```bash
cd artifacts/logic-final-20260922
sha256sum -c SHA256SUMS.txt
```

## Re-score from frozen predictions (no LLM or GPU needed)

```bash
uv sync
A=artifacts/logic-final-20260922
for m in qwen llama31 mistral; do
  # General and safety cases (120)
  uv run aeroecad impact-intent-comprehensive-score \
    --package-dir $A/benchmark/intent_comprehensive \
    --prediction-dir $A/results/comprehensive/impact_v26_comprehensive_${m}_predictions \
    --output-dir rescored/impact_v26_comprehensive_${m}_scored
  # Targeted semantic cases (48)
  uv run aeroecad impact-intent-semantic-score \
    --package-dir $A/benchmark/intent_semantic_extension \
    --prediction-dir $A/results/semantic/impact_final_semantic_${m}_predictions \
    --output-dir rescored/impact_final_semantic_${m}_scored
done
```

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

## History

This repository started as AeroECAD-Agent v0.2, a rule-checking prototype with a 170-design synthetic benchmark
(`benchmark/synthetic_benchmark.jsonl`, `WINDOWS_RUN_GUIDE.md`). That earlier work is kept for provenance and is not part of LOGIC.

## Citation

See `CITATION.cff`, or cite the Zenodo DOI above.

## License

Code: MIT (see `LICENSE`). Benchmark data and results: [TODO: e.g. CC BY 4.0].
