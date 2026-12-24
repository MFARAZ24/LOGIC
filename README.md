# LOGIC: An LLM Benchmark for Intent-Grounded Change Impact in Aerospace Electrical Systems

Code, benchmark and frozen results for the IEEE Aerospace Conference 2027 paper.

Archived release: **https://doi.org/10.5281/zenodo.25399823**

LOGIC tests whether a method can pick, from the changes observed between two ECAD revisions, the ones an
engineering request actually authorizes, or abstain when it cannot. Selected changes are then propagated
through a typed electrical traceability graph, so selection and propagation errors are measured separately.
All data is synthetic.

## Benchmark

| Group | Scenarios | Package |
|---|---|---|
| General controlled selection | 96 | `benchmark/v26/intent_comprehensive/` |
| Safety abstention | 24 | same package |
| Targeted semantic challenges (exploratory) | 48 | `benchmark/final/intent_semantic_extension/` |

Qwen2.5-7B, Llama3.1-8B and Mistral-7B each ran on all 168 scenarios, giving 504 frozen predictions.

## Results

Everything behind the paper's tables and figures is in `artifacts/logic-final-20260922/`, except the token-lexical
baseline on the general and safety cases, which is in `results/impact_final_token_lexical_general/`.
Other folders under `results/` come from earlier versions and are not used in the paper.

## Reproduce the scores (no LLM or GPU needed)

```bash
uv sync
A=artifacts/logic-final-20260922
for m in qwen llama31 mistral; do
  uv run aeroecad impact-intent-comprehensive-score \
    --package-dir $A/benchmark/intent_comprehensive \
    --prediction-dir $A/results/comprehensive/impact_v26_comprehensive_${m}_predictions \
    --output-dir rescored/impact_v26_comprehensive_${m}_scored
  uv run aeroecad impact-intent-semantic-score \
    --package-dir $A/benchmark/intent_semantic_extension \
    --prediction-dir $A/results/semantic/impact_final_semantic_${m}_predictions \
    --output-dir rescored/impact_final_semantic_${m}_scored
done
```

See [docs/REPRODUCE.md](docs/REPRODUCE.md) for model settings, the full results map and how to regenerate predictions.

## Citation and license

To cite, see [CITATION.cff](CITATION.cff). Code, data and results are under the [MIT license](LICENSE).
The older AeroECAD-Agent v0.2 files are kept for provenance and are not part of LOGIC.
