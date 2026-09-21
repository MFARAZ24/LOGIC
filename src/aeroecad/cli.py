from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .catalog import load_catalog
from .e2e import run_e2e_prototype
from .evaluation import evaluate, save_results
from .generator import generate_benchmark, read_jsonl, write_jsonl
from .heldout import DEFAULT_BENCHMARK as HELDOUT_BENCHMARK
from .heldout import DEFAULT_OUTPUT as HELDOUT_OUTPUT
from .heldout import DEFAULT_SEED as HELDOUT_SEED
from .heldout import prepare_heldout_benchmark, run_heldout_evaluation
from .impact_agent import IMPACT_MODES
from .impact_assurance_v2 import DEFAULT_OUTPUT as ASSURANCE_V2_OUTPUT
from .impact_assurance_v2 import run_assurance_v2
from .impact_comparison import DEFAULT_COMPARISON_OUTPUT, run_impact_comparison
from .impact_comprehensive_v26 import DEFAULT_AUDIT as COMPREHENSIVE_AUDIT
from .impact_comprehensive_v26 import DEFAULT_CANDIDATE_COUNTS as COMPREHENSIVE_CANDIDATE_COUNTS
from .impact_comprehensive_v26 import DEFAULT_GRAPH_SIZES as COMPREHENSIVE_GRAPH_SIZES
from .impact_comprehensive_v26 import DEFAULT_PACKAGE as COMPREHENSIVE_PACKAGE
from .impact_comprehensive_v26 import DEFAULT_PREDICTIONS as COMPREHENSIVE_PREDICTIONS
from .impact_comprehensive_v26 import DEFAULT_SCORES as COMPREHENSIVE_SCORES
from .impact_comprehensive_v26 import audit_comprehensive_prompts, prepare_comprehensive_package
from .impact_comprehensive_v26 import run_comprehensive_predictions, score_comprehensive_predictions
from .impact_controlled_scaling import DEFAULT_AUDIT as CONTROLLED_AUDIT
from .impact_controlled_scaling import DEFAULT_CANDIDATE_COUNTS as CONTROLLED_CANDIDATE_COUNTS
from .impact_controlled_scaling import DEFAULT_PACKAGE as CONTROLLED_PACKAGE
from .impact_controlled_scaling import DEFAULT_PREDICTIONS as CONTROLLED_PREDICTIONS
from .impact_controlled_scaling import DEFAULT_SCORES as CONTROLLED_SCORES
from .impact_controlled_scaling import audit_controlled_prompts, prepare_controlled_scaling_package
from .impact_controlled_scaling import run_controlled_predictions, score_controlled_predictions
from .impact_evaluation import DEFAULT_BENCHMARK as IMPACT_BENCHMARK
from .impact_evaluation import DEFAULT_OUTPUT as IMPACT_OUTPUT
from .impact_evaluation import DEFAULT_SEED as IMPACT_SEED
from .impact_evaluation import prepare_impact_development, run_impact_development
from .impact_heldout import DEFAULT_BENCHMARK as IMPACT_HELDOUT_BENCHMARK
from .impact_heldout import DEFAULT_OUTPUT as IMPACT_HELDOUT_OUTPUT
from .impact_heldout import DEFAULT_SEED as IMPACT_HELDOUT_SEED
from .impact_heldout import prepare_impact_heldout, run_impact_heldout
from .impact_intent import DEFAULT_BENCHMARK as INTENT_BENCHMARK
from .impact_intent import DEFAULT_OUTPUT as INTENT_OUTPUT
from .impact_intent import DEFAULT_SEED as INTENT_SEED
from .impact_intent import prepare_intent_development, run_intent_baselines
from .impact_intent_llm import DEFAULT_OUTPUT as INTENT_QWEN_OUTPUT
from .impact_intent_llm import run_intent_qwen
from .impact_intent_heldout_v15 import CASES_PER_TYPE as INTENT_HELDOUT_CASES_PER_TYPE
from .impact_intent_heldout_v15 import DEFAULT_BENCHMARK as INTENT_HELDOUT_BENCHMARK
from .impact_intent_heldout_v15 import DEFAULT_PACKAGE as INTENT_HELDOUT_PACKAGE
from .impact_intent_heldout_v15 import DEFAULT_SEED as INTENT_HELDOUT_SEED
from .impact_intent_heldout_v15 import prepare_intent_heldout
from .impact_intent_protocol import DEFAULT_PACKAGE as INTENT_SEPARATED_PACKAGE
from .impact_intent_protocol import DEFAULT_BASELINE_PREDICTIONS as INTENT_BASELINE_PREDICTIONS
from .impact_intent_protocol import DEFAULT_BASELINE_SCORES as INTENT_BASELINE_SCORES
from .impact_intent_protocol import DEFAULT_PREDICTIONS as INTENT_SEPARATED_PREDICTIONS
from .impact_intent_protocol import DEFAULT_SCORES as INTENT_SEPARATED_SCORES
from .impact_intent_protocol import prepare_oracle_separated_package, run_oracle_free_baselines, run_oracle_free_predictions, score_frozen_baselines, score_frozen_predictions
from .impact_load_scaling import DEFAULT_CANDIDATE_COUNTS as LOAD_SCALING_CANDIDATE_COUNTS
from .impact_load_scaling import DEFAULT_PACKAGE as LOAD_SCALING_PACKAGE
from .impact_load_scaling import DEFAULT_PREDICTIONS as LOAD_SCALING_PREDICTIONS
from .impact_load_scaling import DEFAULT_SCORES as LOAD_SCALING_SCORES
from .impact_load_scaling import prepare_load_scaling_package, run_load_scaling_predictions, score_load_scaling_predictions
from .impact_rich_load_scaling import DEFAULT_AUDIT as RICH_LOAD_AUDIT
from .impact_rich_load_scaling import DEFAULT_CANDIDATE_COUNTS as RICH_LOAD_CANDIDATE_COUNTS
from .impact_rich_load_scaling import DEFAULT_PACKAGE as RICH_LOAD_PACKAGE
from .impact_rich_load_scaling import DEFAULT_PREDICTIONS as RICH_LOAD_PREDICTIONS
from .impact_rich_load_scaling import DEFAULT_SCORES as RICH_LOAD_SCORES
from .impact_rich_load_scaling import REPRESENTATIONS as RICH_LOAD_REPRESENTATIONS
from .impact_rich_load_scaling import audit_rich_load_prompts, prepare_rich_load_scaling_package
from .impact_rich_load_scaling import run_rich_load_predictions, score_rich_load_predictions
from .impact_scalability import DEFAULT_CANDIDATE_COUNTS as SCALABILITY_CANDIDATE_COUNTS
from .impact_scalability import DEFAULT_DESIGN_SIZES as SCALABILITY_DESIGN_SIZES
from .impact_scalability import DEFAULT_FIXED_CANDIDATE_COUNT as SCALABILITY_FIXED_CANDIDATE_COUNT
from .impact_scalability import DEFAULT_FIXED_DESIGN_SIZE as SCALABILITY_FIXED_DESIGN_SIZE
from .impact_scalability import DEFAULT_OUTPUT as SCALABILITY_OUTPUT
from .impact_scalability import run_scalability_benchmark
from .impact_semantic_gate import DEFAULT_PACKAGE as GATE_PACKAGE
from .impact_semantic_gate import DEFAULT_PREDICTIONS as GATE_PREDICTIONS
from .impact_semantic_gate import DEFAULT_SCORES as GATE_SCORES
from .impact_semantic_gate import prepare_gate_package, run_gate_predictions, score_gate_predictions
from .impact_semantic_extension import DEFAULT_AUDIT as SEMANTIC_AUDIT
from .impact_semantic_extension import DEFAULT_PACKAGE as SEMANTIC_PACKAGE
from .impact_semantic_extension import DEFAULT_PREDICTIONS as SEMANTIC_PREDICTIONS
from .impact_semantic_extension import DEFAULT_SCORES as SEMANTIC_SCORES
from .impact_semantic_extension import audit_semantic_prompts, prepare_semantic_package
from .impact_semantic_extension import run_semantic_predictions, score_semantic_predictions
from .impact_topology_disambiguation import DEFAULT_PACKAGE as TOPOLOGY_PACKAGE
from .impact_topology_disambiguation import DEFAULT_PREDICTIONS as TOPOLOGY_PREDICTIONS
from .impact_topology_disambiguation import DEFAULT_SCORES as TOPOLOGY_SCORES
from .impact_topology_disambiguation import REPRESENTATIONS as TOPOLOGY_REPRESENTATIONS
from .impact_topology_disambiguation import prepare_topology_package, run_topology_predictions, score_topology_predictions
from .llm_evaluation import run_llm_experiment
from .llm_repair import REPAIR_MODES
from .llm_review import LLM_MODES
from .ollama import OllamaClient
from .repair_evaluation import run_repair_experiment

DEFAULT_MODELS = ["qwen2.5:7b", "llama3.1:8b", "mistral:7b"]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AeroECAD-Agent synthetic verification prototype")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "experiment"):
        command = subparsers.add_parser(name)
        command.add_argument("--seed", type=int, default=2027)
        command.add_argument("--cases-per-rule", type=int, default=20)
        command.add_argument("--clean-cases", type=int, default=20)
        command.add_argument("--mixed-cases", type=int, default=50)
        command.add_argument("--benchmark-out", type=Path, default=Path("benchmark/synthetic_benchmark.jsonl"))
        if name == "experiment":
            command.add_argument("--catalog", type=Path, default=None)
            command.add_argument("--output-dir", type=Path, default=Path("results"))
    check = subparsers.add_parser("ollama-check", help="Verify the local Ollama service and installed models")
    check.add_argument("--base-url", default="http://localhost:11434")
    check.add_argument("--timeout", type=float, default=30.0)
    check.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    llm = subparsers.add_parser("llm-experiment", help="Run resumable local-LLM comparison experiments")
    llm.add_argument("--benchmark", type=Path, default=Path("benchmark/synthetic_benchmark.jsonl"))
    llm.add_argument("--catalog", type=Path, default=None)
    llm.add_argument("--output-dir", type=Path, default=Path("results/llm"))
    llm.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    llm.add_argument("--modes", nargs="+", choices=LLM_MODES, default=list(LLM_MODES))
    llm.add_argument("--profile", choices=("smoke", "pilot", "full"), default="pilot")
    llm.add_argument("--base-url", default="http://localhost:11434")
    llm.add_argument("--timeout", type=float, default=300.0)
    llm.add_argument("--seed", type=int, default=2027)
    llm.add_argument("--max-tokens", type=int, default=1200)
    repair = subparsers.add_parser("repair-experiment", help="Run resumable verified-repair experiments")
    repair.add_argument("--benchmark", type=Path, default=Path("benchmark/synthetic_benchmark.jsonl"))
    repair.add_argument("--catalog", type=Path, default=None)
    repair.add_argument("--output-dir", type=Path, default=Path("results/repair"))
    repair.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    repair.add_argument("--repair-mode", choices=REPAIR_MODES, default="llm_direct")
    repair.add_argument("--profile", choices=("smoke", "pilot", "full"), default="smoke")
    repair.add_argument("--base-url", default="http://localhost:11434")
    repair.add_argument("--timeout", type=float, default=300.0)
    repair.add_argument("--seed", type=int, default=2027)
    repair.add_argument("--max-tokens", type=int, default=400)
    prototype = subparsers.add_parser("repair-prototype", help="Run the 25-case end-to-end verified-repair prototype")
    prototype.add_argument("--model", default="qwen2.5:7b")
    prototype.add_argument("--modes", nargs="+", choices=REPAIR_MODES, default=list(REPAIR_MODES))
    prototype.add_argument("--benchmark", type=Path, default=Path("benchmark/v05/repair_e2e_25.jsonl"))
    prototype.add_argument("--output-dir", type=Path, default=Path("results/repair_v05_e2e"))
    prototype.add_argument("--catalog", type=Path, default=None)
    prototype.add_argument("--source-registry", type=Path, default=Path("data/source_registry.json"))
    prototype.add_argument("--base-url", default="http://localhost:11434")
    prototype.add_argument("--timeout", type=float, default=300.0)
    prototype.add_argument("--seed", type=int, default=4107)
    prototype.add_argument("--max-tokens", type=int, default=300)
    prototype.add_argument("--cases-per-type", type=int, default=5)
    prototype.add_argument("--prepare-only", action="store_true")
    heldout = subparsers.add_parser("repair-heldout", help="Run the frozen v0.6 held-out repair evaluation")
    heldout.add_argument("--model", default="qwen2.5:7b")
    heldout.add_argument("--modes", nargs="+", choices=REPAIR_MODES, default=list(REPAIR_MODES))
    heldout.add_argument("--benchmark", type=Path, default=HELDOUT_BENCHMARK)
    heldout.add_argument("--output-dir", type=Path, default=HELDOUT_OUTPUT)
    heldout.add_argument("--catalog", type=Path, default=None)
    heldout.add_argument("--source-registry", type=Path, default=Path("data/source_registry.json"))
    heldout.add_argument("--base-url", default="http://localhost:11434")
    heldout.add_argument("--timeout", type=float, default=300.0)
    heldout.add_argument("--seed", type=int, default=HELDOUT_SEED)
    heldout.add_argument("--max-tokens", type=int, default=300)
    heldout.add_argument("--cases-per-type", type=int, default=5)
    heldout.add_argument("--prepare-only", action="store_true")
    impact = subparsers.add_parser("impact-prototype", help="Run the v0.7 versioned change-impact development prototype")
    impact.add_argument("--benchmark", type=Path, default=IMPACT_BENCHMARK)
    impact.add_argument("--output-dir", type=Path, default=IMPACT_OUTPUT)
    impact.add_argument("--catalog", type=Path, default=None)
    impact.add_argument("--source-registry", type=Path, default=Path("data/source_registry.json"))
    impact.add_argument("--seed", type=int, default=IMPACT_SEED)
    impact.add_argument("--cases-per-type", type=int, default=4)
    impact.add_argument("--prepare-only", action="store_true")
    comparison = subparsers.add_parser("impact-comparison", help="Run the resumable v0.7 change-impact mode comparison")
    comparison.add_argument("--model", default="qwen2.5:7b")
    comparison.add_argument("--modes", nargs="+", choices=IMPACT_MODES, default=list(IMPACT_MODES))
    comparison.add_argument("--benchmark", type=Path, default=IMPACT_BENCHMARK)
    comparison.add_argument("--output-dir", type=Path, default=DEFAULT_COMPARISON_OUTPUT)
    comparison.add_argument("--catalog", type=Path, default=None)
    comparison.add_argument("--base-url", default="http://localhost:11434")
    comparison.add_argument("--timeout", type=float, default=300.0)
    comparison.add_argument("--seed", type=int, default=IMPACT_SEED)
    comparison.add_argument("--max-tokens", type=int, default=2500)
    comparison.add_argument("--retrieval-top-k", type=int, default=12)
    comparison.add_argument("--profile", choices=("smoke", "development"), default="development")
    impact_heldout = subparsers.add_parser("impact-heldout", help="Prepare or run the frozen v0.8 change-impact evaluation")
    impact_heldout.add_argument("--model", default="qwen2.5:7b")
    impact_heldout.add_argument("--modes", nargs="+", choices=IMPACT_MODES, default=list(IMPACT_MODES))
    impact_heldout.add_argument("--benchmark", type=Path, default=IMPACT_HELDOUT_BENCHMARK)
    impact_heldout.add_argument("--output-dir", type=Path, default=IMPACT_HELDOUT_OUTPUT)
    impact_heldout.add_argument("--catalog", type=Path, default=None)
    impact_heldout.add_argument("--source-registry", type=Path, default=Path("data/source_registry.json"))
    impact_heldout.add_argument("--base-url", default="http://localhost:11434")
    impact_heldout.add_argument("--timeout", type=float, default=900.0)
    impact_heldout.add_argument("--seed", type=int, default=IMPACT_HELDOUT_SEED)
    impact_heldout.add_argument("--max-tokens", type=int, default=2500)
    impact_heldout.add_argument("--retrieval-top-k", type=int, default=12)
    impact_heldout.add_argument("--cases-per-type", type=int, default=5)
    impact_heldout.add_argument("--prepare-only", action="store_true")
    assurance_v2 = subparsers.add_parser("impact-assurance-v2", help="Run the resumable v0.9 tool-observing assurance-agent development experiment")
    assurance_v2.add_argument("--model", default="qwen2.5:7b")
    assurance_v2.add_argument("--benchmark", type=Path, default=IMPACT_BENCHMARK)
    assurance_v2.add_argument("--output-dir", type=Path, default=ASSURANCE_V2_OUTPUT)
    assurance_v2.add_argument("--catalog", type=Path, default=None)
    assurance_v2.add_argument("--base-url", default="http://localhost:11434")
    assurance_v2.add_argument("--timeout", type=float, default=900.0)
    assurance_v2.add_argument("--seed", type=int, default=9107)
    assurance_v2.add_argument("--max-tokens", type=int, default=2500)
    assurance_v2.add_argument("--profile", choices=("smoke", "development"), default="smoke")
    intent = subparsers.add_parser("impact-intent", help="Prepare or run the deterministic v1.0 intent-grounding controls")
    intent.add_argument("--benchmark", type=Path, default=INTENT_BENCHMARK)
    intent.add_argument("--output-dir", type=Path, default=INTENT_OUTPUT)
    intent.add_argument("--catalog", type=Path, default=None)
    intent.add_argument("--source-registry", type=Path, default=Path("data/source_registry.json"))
    intent.add_argument("--seed", type=int, default=INTENT_SEED)
    intent.add_argument("--cases-per-type", type=int, default=4)
    intent.add_argument("--prepare-only", action="store_true")
    intent_qwen = subparsers.add_parser("impact-intent-qwen", help="Run the combined v1.3 development diagnostic; do not use for held-out evaluation")
    intent_qwen.add_argument("--model", default="qwen2.5:7b")
    intent_qwen.add_argument("--benchmark", type=Path, default=INTENT_BENCHMARK)
    intent_qwen.add_argument("--output-dir", type=Path, default=INTENT_QWEN_OUTPUT)
    intent_qwen.add_argument("--catalog", type=Path, default=None)
    intent_qwen.add_argument("--base-url", default="http://localhost:11434")
    intent_qwen.add_argument("--timeout", type=float, default=900.0)
    intent_qwen.add_argument("--seed", type=int, default=11107)
    intent_qwen.add_argument("--max-tokens", type=int, default=300)
    intent_qwen.add_argument("--profile", choices=("smoke", "development"), default="smoke")
    intent_separate = subparsers.add_parser("impact-intent-separate", help="Create physically separate model-input and oracle-reference files")
    intent_separate.add_argument("--benchmark", type=Path, default=INTENT_BENCHMARK)
    intent_separate.add_argument("--package-dir", type=Path, default=INTENT_SEPARATED_PACKAGE)
    intent_separate.add_argument("--catalog", type=Path, default=None)
    intent_predict = subparsers.add_parser("impact-intent-predict", help="Run Qwen using only the oracle-free input package")
    intent_predict.add_argument("--model", default="qwen2.5:7b")
    intent_predict.add_argument("--package-dir", type=Path, default=INTENT_SEPARATED_PACKAGE)
    intent_predict.add_argument("--output-dir", type=Path, default=INTENT_SEPARATED_PREDICTIONS)
    intent_predict.add_argument("--base-url", default="http://localhost:11434")
    intent_predict.add_argument("--timeout", type=float, default=900.0)
    intent_predict.add_argument("--seed", type=int, default=11107)
    intent_predict.add_argument("--max-tokens", type=int, default=300)
    intent_score = subparsers.add_parser("impact-intent-score", help="Score frozen predictions against the separate oracle reference")
    intent_score.add_argument("--package-dir", type=Path, default=INTENT_SEPARATED_PACKAGE)
    intent_score.add_argument("--prediction-dir", type=Path, default=INTENT_SEPARATED_PREDICTIONS)
    intent_score.add_argument("--output-dir", type=Path, default=INTENT_SEPARATED_SCORES)
    baseline_predict = subparsers.add_parser("impact-intent-baseline-predict", help="Freeze deterministic controls using only the oracle-free input package")
    baseline_predict.add_argument("--package-dir", type=Path, default=INTENT_SEPARATED_PACKAGE)
    baseline_predict.add_argument("--output-dir", type=Path, default=INTENT_BASELINE_PREDICTIONS)
    baseline_score = subparsers.add_parser("impact-intent-baseline-score", help="Score frozen deterministic controls against the separate oracle reference")
    baseline_score.add_argument("--package-dir", type=Path, default=INTENT_SEPARATED_PACKAGE)
    baseline_score.add_argument("--prediction-dir", type=Path, default=INTENT_BASELINE_PREDICTIONS)
    baseline_score.add_argument("--output-dir", type=Path, default=INTENT_BASELINE_SCORES)
    intent_heldout = subparsers.add_parser("impact-intent-heldout-prepare", help="Freeze the v1.5 held-out benchmark and oracle-separated input package without model calls")
    intent_heldout.add_argument("--benchmark", type=Path, default=INTENT_HELDOUT_BENCHMARK)
    intent_heldout.add_argument("--package-dir", type=Path, default=INTENT_HELDOUT_PACKAGE)
    intent_heldout.add_argument("--catalog", type=Path, default=None)
    intent_heldout.add_argument("--source-registry", type=Path, default=Path("data/source_registry.json"))
    intent_heldout.add_argument("--seed", type=int, default=INTENT_HELDOUT_SEED)
    intent_heldout.add_argument("--cases-per-type", type=int, default=INTENT_HELDOUT_CASES_PER_TYPE)
    scalability = subparsers.add_parser(
        "impact-intent-scalability",
        help="Measure deterministic intent-graph scaling without model or oracle calls",
    )
    scalability.add_argument("--output-dir", type=Path, default=SCALABILITY_OUTPUT)
    scalability.add_argument("--design-sizes", nargs="+", type=int, default=list(SCALABILITY_DESIGN_SIZES))
    scalability.add_argument(
        "--candidate-counts", nargs="+", type=int, default=list(SCALABILITY_CANDIDATE_COUNTS)
    )
    scalability.add_argument("--fixed-design-size", type=int, default=SCALABILITY_FIXED_DESIGN_SIZE)
    scalability.add_argument("--fixed-candidate-count", type=int, default=SCALABILITY_FIXED_CANDIDATE_COUNT)
    scalability.add_argument("--repetitions", type=int, default=3)
    scalability.add_argument("--max-depth", type=int, default=3)
    scalability.add_argument("--seed", type=int, default=1907)
    scalability.add_argument("--skip-memory-profile", action="store_true")
    scalability.add_argument("--full-factorial", action="store_true")
    load_prepare = subparsers.add_parser("impact-intent-load-prepare", help="Freeze the oracle-separated candidate-load benchmark")
    load_prepare.add_argument("--package-dir", type=Path, default=LOAD_SCALING_PACKAGE)
    load_prepare.add_argument("--graph-nodes", type=int, default=10_000)
    load_prepare.add_argument("--candidate-counts", nargs="+", type=int, default=list(LOAD_SCALING_CANDIDATE_COUNTS))
    load_prepare.add_argument("--trials-per-count", type=int, default=4)
    load_prepare.add_argument("--max-depth", type=int, default=3)
    load_prepare.add_argument("--seed", type=int, default=2007)
    load_predict = subparsers.add_parser("impact-intent-load-predict", help="Run resumable oracle-free candidate-load inference")
    load_predict.add_argument("--model", default="qwen2.5:7b")
    load_predict.add_argument("--package-dir", type=Path, default=LOAD_SCALING_PACKAGE)
    load_predict.add_argument("--output-dir", type=Path, default=LOAD_SCALING_PREDICTIONS)
    load_predict.add_argument("--base-url", default="http://localhost:11434")
    load_predict.add_argument("--timeout", type=float, default=900.0)
    load_predict.add_argument("--seed", type=int, default=2007)
    load_predict.add_argument("--max-tokens", type=int, default=300)
    load_predict.add_argument("--num-ctx", type=int, default=8192)
    load_score = subparsers.add_parser("impact-intent-load-score", help="Score frozen candidate-load predictions offline")
    load_score.add_argument("--package-dir", type=Path, default=LOAD_SCALING_PACKAGE)
    load_score.add_argument("--prediction-dir", type=Path, default=LOAD_SCALING_PREDICTIONS)
    load_score.add_argument("--output-dir", type=Path, default=LOAD_SCALING_SCORES)
    topology_prepare = subparsers.add_parser("impact-intent-topology-prepare", help="Freeze the oracle-separated topology-disambiguation benchmark")
    topology_prepare.add_argument("--package-dir", type=Path, default=TOPOLOGY_PACKAGE)
    topology_prepare.add_argument("--cases-per-type", type=int, default=4)
    topology_prepare.add_argument("--max-depth", type=int, default=3)
    topology_prepare.add_argument("--seed", type=int, default=2207)
    topology_predict = subparsers.add_parser("impact-intent-topology-predict", help="Run resumable oracle-free topology-disambiguation inference")
    topology_predict.add_argument("--model", default="qwen2.5:7b")
    topology_predict.add_argument("--representation", choices=TOPOLOGY_REPRESENTATIONS, default="compact_delta")
    topology_predict.add_argument("--package-dir", type=Path, default=TOPOLOGY_PACKAGE)
    topology_predict.add_argument("--output-dir", type=Path, default=TOPOLOGY_PREDICTIONS)
    topology_predict.add_argument("--base-url", default="http://localhost:11434")
    topology_predict.add_argument("--timeout", type=float, default=900.0)
    topology_predict.add_argument("--seed", type=int, default=2207)
    topology_predict.add_argument("--max-tokens", type=int, default=300)
    topology_predict.add_argument("--num-ctx", type=int, default=8192)
    topology_score = subparsers.add_parser("impact-intent-topology-score", help="Score frozen topology-disambiguation predictions offline")
    topology_score.add_argument("--package-dir", type=Path, default=TOPOLOGY_PACKAGE)
    topology_score.add_argument("--prediction-dir", type=Path, default=TOPOLOGY_PREDICTIONS)
    topology_score.add_argument("--output-dir", type=Path, default=TOPOLOGY_SCORES)
    gate_prepare = subparsers.add_parser("impact-intent-gate-prepare", help="Freeze the oracle-separated semantic-gate benchmark")
    gate_prepare.add_argument("--package-dir", type=Path, default=GATE_PACKAGE)
    gate_prepare.add_argument("--cases-per-type", type=int, default=5)
    gate_prepare.add_argument("--max-depth", type=int, default=3)
    gate_prepare.add_argument("--seed", type=int, default=2309)
    gate_predict = subparsers.add_parser("impact-intent-gate-predict", help="Run resumable oracle-free semantic-gate inference")
    gate_predict.add_argument("--model", default="qwen2.5:7b")
    gate_predict.add_argument("--package-dir", type=Path, default=GATE_PACKAGE)
    gate_predict.add_argument("--output-dir", type=Path, default=GATE_PREDICTIONS)
    gate_predict.add_argument("--base-url", default="http://localhost:11434")
    gate_predict.add_argument("--timeout", type=float, default=900.0)
    gate_predict.add_argument("--seed", type=int, default=2309)
    gate_predict.add_argument("--max-tokens", type=int, default=300)
    gate_predict.add_argument("--num-ctx", type=int, default=8192)
    gate_score = subparsers.add_parser("impact-intent-gate-score", help="Score frozen semantic-gate predictions offline")
    gate_score.add_argument("--package-dir", type=Path, default=GATE_PACKAGE)
    gate_score.add_argument("--prediction-dir", type=Path, default=GATE_PREDICTIONS)
    gate_score.add_argument("--output-dir", type=Path, default=GATE_SCORES)
    rich_prepare = subparsers.add_parser(
        "impact-intent-rich-load-prepare",
        help="Freeze paired compact and metadata-rich candidate-load inputs",
    )
    rich_prepare.add_argument("--package-dir", type=Path, default=RICH_LOAD_PACKAGE)
    rich_prepare.add_argument("--graph-nodes", type=int, default=10_000)
    rich_prepare.add_argument("--candidate-counts", nargs="+", type=int, default=list(RICH_LOAD_CANDIDATE_COUNTS))
    rich_prepare.add_argument("--trials-per-count", type=int, default=4)
    rich_prepare.add_argument("--max-depth", type=int, default=3)
    rich_prepare.add_argument("--seed", type=int, default=2409)
    rich_audit = subparsers.add_parser(
        "impact-intent-rich-load-audit",
        help="Audit frozen rich-load prompt sizes without model calls",
    )
    rich_audit.add_argument("--package-dir", type=Path, default=RICH_LOAD_PACKAGE)
    rich_audit.add_argument("--output-dir", type=Path, default=RICH_LOAD_AUDIT)
    rich_audit.add_argument("--representation", choices=RICH_LOAD_REPRESENTATIONS, default="rich_local_graph_delta")
    rich_audit.add_argument("--num-ctx", type=int, default=32_768)
    rich_audit.add_argument("--max-tokens", type=int, default=300)
    rich_audit.add_argument("--assumed-chars-per-token", type=float, default=2.0)
    rich_predict = subparsers.add_parser(
        "impact-intent-rich-load-predict",
        help="Run resumable oracle-free inference on a rich-load representation",
    )
    rich_predict.add_argument("--model", default="qwen2.5:7b")
    rich_predict.add_argument("--representation", choices=RICH_LOAD_REPRESENTATIONS, default="rich_local_graph_delta")
    rich_predict.add_argument("--package-dir", type=Path, default=RICH_LOAD_PACKAGE)
    rich_predict.add_argument("--output-dir", type=Path, default=RICH_LOAD_PREDICTIONS)
    rich_predict.add_argument("--base-url", default="http://localhost:11434")
    rich_predict.add_argument("--timeout", type=float, default=900.0)
    rich_predict.add_argument("--seed", type=int, default=2409)
    rich_predict.add_argument("--max-tokens", type=int, default=300)
    rich_predict.add_argument("--num-ctx", type=int, default=32_768)
    rich_score = subparsers.add_parser(
        "impact-intent-rich-load-score",
        help="Score frozen rich-load predictions with the separate oracle",
    )
    rich_score.add_argument("--package-dir", type=Path, default=RICH_LOAD_PACKAGE)
    rich_score.add_argument("--prediction-dir", type=Path, default=RICH_LOAD_PREDICTIONS)
    rich_score.add_argument("--output-dir", type=Path, default=RICH_LOAD_SCORES)
    controlled_prepare = subparsers.add_parser(
        "impact-intent-controlled-prepare",
        help="Freeze the v2.5 controlled load, similarity, position, and abstention benchmark",
    )
    controlled_prepare.add_argument("--package-dir", type=Path, default=CONTROLLED_PACKAGE)
    controlled_prepare.add_argument("--graph-nodes", type=int, default=10_000)
    controlled_prepare.add_argument("--candidate-counts", nargs="+", type=int, default=list(CONTROLLED_CANDIDATE_COUNTS))
    controlled_prepare.add_argument("--max-depth", type=int, default=3)
    controlled_prepare.add_argument("--seed", type=int, default=2509)
    controlled_audit = subparsers.add_parser(
        "impact-intent-controlled-audit", help="Audit v2.5 prompts without model or oracle calls",
    )
    controlled_audit.add_argument("--package-dir", type=Path, default=CONTROLLED_PACKAGE)
    controlled_audit.add_argument("--output-dir", type=Path, default=CONTROLLED_AUDIT)
    controlled_audit.add_argument("--num-ctx", type=int, default=32_768)
    controlled_audit.add_argument("--max-tokens", type=int, default=300)
    controlled_audit.add_argument("--assumed-chars-per-token", type=float, default=2.0)
    controlled_predict = subparsers.add_parser(
        "impact-intent-controlled-predict", help="Run resumable oracle-free v2.5 inference without a gate",
    )
    controlled_predict.add_argument("--model", default="qwen2.5:7b")
    controlled_predict.add_argument("--package-dir", type=Path, default=CONTROLLED_PACKAGE)
    controlled_predict.add_argument("--output-dir", type=Path, default=CONTROLLED_PREDICTIONS)
    controlled_predict.add_argument("--base-url", default="http://localhost:11434")
    controlled_predict.add_argument("--timeout", type=float, default=900.0)
    controlled_predict.add_argument("--seed", type=int, default=2509)
    controlled_predict.add_argument("--max-tokens", type=int, default=300)
    controlled_predict.add_argument("--num-ctx", type=int, default=32_768)
    controlled_score = subparsers.add_parser(
        "impact-intent-controlled-score", help="Score frozen v2.5 predictions with the separate oracle",
    )
    controlled_score.add_argument("--package-dir", type=Path, default=CONTROLLED_PACKAGE)
    controlled_score.add_argument("--prediction-dir", type=Path, default=CONTROLLED_PREDICTIONS)
    controlled_score.add_argument("--output-dir", type=Path, default=CONTROLLED_SCORES)
    comprehensive_prepare = subparsers.add_parser(
        "impact-intent-comprehensive-prepare",
        help="Freeze the v2.6 paired load, safety, gate, and graph-replay benchmark",
    )
    comprehensive_prepare.add_argument("--package-dir", type=Path, default=COMPREHENSIVE_PACKAGE)
    comprehensive_prepare.add_argument("--candidate-counts", nargs="+", type=int, default=list(COMPREHENSIVE_CANDIDATE_COUNTS))
    comprehensive_prepare.add_argument("--graph-sizes", nargs="+", type=int, default=list(COMPREHENSIVE_GRAPH_SIZES))
    comprehensive_prepare.add_argument("--max-depth", type=int, default=3)
    comprehensive_prepare.add_argument("--seed", type=int, default=2609)
    comprehensive_audit = subparsers.add_parser("impact-intent-comprehensive-audit", help="Audit v2.6 prompts without model or oracle calls")
    comprehensive_audit.add_argument("--package-dir", type=Path, default=COMPREHENSIVE_PACKAGE)
    comprehensive_audit.add_argument("--output-dir", type=Path, default=COMPREHENSIVE_AUDIT)
    comprehensive_audit.add_argument("--num-ctx", type=int, default=32_768)
    comprehensive_audit.add_argument("--max-tokens", type=int, default=300)
    comprehensive_audit.add_argument("--assumed-chars-per-token", type=float, default=2.0)
    comprehensive_predict = subparsers.add_parser("impact-intent-comprehensive-predict", help="Run resumable oracle-free v2.6 inference and derive gated output")
    comprehensive_predict.add_argument("--model", default="qwen2.5:7b")
    comprehensive_predict.add_argument("--package-dir", type=Path, default=COMPREHENSIVE_PACKAGE)
    comprehensive_predict.add_argument("--output-dir", type=Path, default=COMPREHENSIVE_PREDICTIONS)
    comprehensive_predict.add_argument("--base-url", default="http://localhost:11434")
    comprehensive_predict.add_argument("--timeout", type=float, default=900.0)
    comprehensive_predict.add_argument("--seed", type=int, default=2609)
    comprehensive_predict.add_argument("--max-tokens", type=int, default=300)
    comprehensive_predict.add_argument("--num-ctx", type=int, default=32_768)
    comprehensive_score = subparsers.add_parser("impact-intent-comprehensive-score", help="Score frozen v2.6 modes and replay graph scales offline")
    comprehensive_score.add_argument("--package-dir", type=Path, default=COMPREHENSIVE_PACKAGE)
    comprehensive_score.add_argument("--prediction-dir", type=Path, default=COMPREHENSIVE_PREDICTIONS)
    comprehensive_score.add_argument("--output-dir", type=Path, default=COMPREHENSIVE_SCORES)
    comprehensive_score.add_argument("--skip-graph-replay", action="store_true")
    semantic_prepare = subparsers.add_parser("impact-intent-semantic-prepare", help="Freeze the paired semantic-extension benchmark")
    semantic_prepare.add_argument("--package-dir", type=Path, default=SEMANTIC_PACKAGE)
    semantic_prepare.add_argument("--seed", type=int, default=2709)
    semantic_prepare.add_argument("--max-depth", type=int, default=3)
    semantic_prepare.add_argument("--graph-sizes", nargs="+", type=int, default=[1_000, 10_000, 100_000])
    semantic_audit = subparsers.add_parser("impact-intent-semantic-audit", help="Audit semantic-extension prompts without model calls")
    semantic_audit.add_argument("--package-dir", type=Path, default=SEMANTIC_PACKAGE)
    semantic_audit.add_argument("--output-dir", type=Path, default=SEMANTIC_AUDIT)
    semantic_audit.add_argument("--num-ctx", type=int, default=32_768)
    semantic_audit.add_argument("--max-tokens", type=int, default=300)
    semantic_predict = subparsers.add_parser("impact-intent-semantic-predict", help="Run resumable oracle-free semantic-extension inference")
    semantic_predict.add_argument("--model", default="qwen2.5:7b")
    semantic_predict.add_argument("--package-dir", type=Path, default=SEMANTIC_PACKAGE)
    semantic_predict.add_argument("--output-dir", type=Path, default=SEMANTIC_PREDICTIONS)
    semantic_predict.add_argument("--base-url", default="http://localhost:11434")
    semantic_predict.add_argument("--timeout", type=float, default=900.0)
    semantic_predict.add_argument("--seed", type=int, default=2709)
    semantic_predict.add_argument("--max-tokens", type=int, default=300)
    semantic_predict.add_argument("--num-ctx", type=int, default=32_768)
    semantic_score = subparsers.add_parser("impact-intent-semantic-score", help="Score frozen semantic-extension predictions offline")
    semantic_score.add_argument("--package-dir", type=Path, default=SEMANTIC_PACKAGE)
    semantic_score.add_argument("--prediction-dir", type=Path, default=SEMANTIC_PREDICTIONS)
    semantic_score.add_argument("--output-dir", type=Path, default=SEMANTIC_SCORES)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "ollama-check":
        client = OllamaClient(args.base_url, args.timeout)
        available = client.ensure_models(args.models)
        print(json.dumps({"status": "ready", "base_url": args.base_url, "requested_models": args.models, "installed_models": available}, indent=2))
        return
    if args.command == "repair-experiment":
        if not args.benchmark.exists():
            raise FileNotFoundError(f"Benchmark not found: {args.benchmark}. Run 'aeroecad generate' first.")
        summary = run_repair_experiment(read_jsonl(args.benchmark), load_catalog(args.catalog), args.models, args.profile, args.output_dir, args.base_url, args.timeout, args.seed, args.max_tokens, args.repair_mode, args.benchmark)
        print(json.dumps({"status": "complete", "profile": args.profile, "repair_mode": args.repair_mode, "scenario_count": summary["scenario_count"], "models": args.models, "results": str(args.output_dir)}, indent=2))
        return
    if args.command == "repair-prototype":
        summary = run_e2e_prototype(
            args.model, tuple(args.modes), args.benchmark, args.output_dir, args.catalog,
            args.source_registry, args.base_url, args.timeout, args.seed, args.max_tokens,
            args.cases_per_type, args.prepare_only,
        )
        print(json.dumps({
            "status": summary.get("status", "complete"), "scenario_count": summary["scenario_count"],
            "model": None if args.prepare_only else args.model, "benchmark": str(args.benchmark),
            "results": None if args.prepare_only else str(args.output_dir),
        }, indent=2))
        return
    if args.command == "repair-heldout":
        if args.prepare_only:
            scenarios, manifest = prepare_heldout_benchmark(
                args.benchmark, args.catalog, args.source_registry, args.seed, args.cases_per_type,
            )
            result = {
                "status": "prepared", "scenario_count": len(scenarios),
                "benchmark": str(args.benchmark), "benchmark_sha256": manifest["benchmark_sha256"],
            }
        else:
            metrics = run_heldout_evaluation(
                args.model, tuple(args.modes), args.benchmark, args.output_dir, args.catalog,
                args.base_url, args.timeout, args.seed, args.max_tokens,
            )
            result = {
                "status": "complete", "scenario_count": metrics["scenario_count"],
                "model": args.model, "results": str(args.output_dir),
            }
        print(json.dumps(result, indent=2))
        return
    if args.command == "impact-prototype":
        if args.prepare_only:
            scenarios, manifest = prepare_impact_development(
                args.benchmark, args.catalog, args.source_registry, args.seed, args.cases_per_type,
            )
            result = {
                "status": "prepared", "scenario_count": len(scenarios),
                "benchmark": str(args.benchmark), "benchmark_sha256": manifest["benchmark_sha256"],
                "split": "development",
            }
        else:
            metrics = run_impact_development(args.benchmark, args.output_dir, args.catalog)
            result = {
                "status": "complete", "scenario_count": metrics["scenario_count"],
                "mode": metrics["mode"], "results": str(args.output_dir), "split": "development",
            }
        print(json.dumps(result, indent=2))
        return
    if args.command == "impact-comparison":
        metrics = run_impact_comparison(
            args.model, tuple(args.modes), args.benchmark, args.output_dir, args.catalog,
            args.base_url, args.timeout, args.seed, args.max_tokens, args.retrieval_top_k, args.profile,
        )
        print(json.dumps({
            "status": "complete", "scenario_count": metrics["scenario_count"], "model": args.model,
            "modes": list(metrics["modes"]), "profile": args.profile, "results": str(args.output_dir),
        }, indent=2))
        return
    if args.command == "impact-heldout":
        if args.prepare_only:
            scenarios, manifest = prepare_impact_heldout(
                args.benchmark, args.catalog, args.source_registry, args.seed, args.cases_per_type,
            )
            result = {
                "status": "prepared", "scenario_count": len(scenarios), "benchmark": str(args.benchmark),
                "benchmark_sha256": manifest["benchmark_sha256"], "split": "heldout",
            }
        else:
            metrics = run_impact_heldout(
                args.model, tuple(args.modes), args.benchmark, args.output_dir, args.catalog,
                args.base_url, args.timeout, args.seed, args.max_tokens, args.retrieval_top_k,
            )
            result = {
                "status": "complete", "scenario_count": metrics["scenario_count"], "model": args.model,
                "modes": list(metrics["modes"]), "profile": "heldout", "results": str(args.output_dir),
            }
        print(json.dumps(result, indent=2))
        return
    if args.command == "impact-assurance-v2":
        metrics = run_assurance_v2(
            args.model, args.benchmark, args.output_dir, args.catalog, args.base_url,
            args.timeout, args.seed, args.max_tokens, args.profile,
        )
        print(json.dumps({
            "status": "complete", "scenario_count": metrics["scenario_count"], "model": args.model,
            "profile": args.profile, "stages": list(metrics["stages"]), "results": str(args.output_dir),
        }, indent=2))
        return
    if args.command == "impact-intent":
        if args.prepare_only:
            scenarios, manifest = prepare_intent_development(args.benchmark, args.catalog, args.source_registry, args.seed, args.cases_per_type)
            result = {"status": "prepared", "scenario_count": len(scenarios), "benchmark": str(args.benchmark), "benchmark_sha256": manifest["benchmark_sha256"], "split": "development", "llm_calls": 0}
        else:
            metrics = run_intent_baselines(args.benchmark, args.output_dir, args.catalog)
            result = {"status": "complete", "scenario_count": metrics["scenario_count"], "modes": list(metrics["modes"]), "results": str(args.output_dir), "llm_calls": 0}
        print(json.dumps(result, indent=2))
        return
    if args.command == "impact-intent-qwen":
        metrics = run_intent_qwen(args.model, args.benchmark, args.output_dir, args.catalog, args.base_url, args.timeout, args.seed, args.max_tokens, args.profile)
        print(json.dumps({
            "status": "complete", "scenario_count": metrics["scenario_count"], "model": args.model,
            "mode": "qwen_intent_graph", "profile": args.profile, "results": str(args.output_dir),
            "llm_calls": metrics["modes"]["qwen_intent_graph"]["llm_call_count"],
        }, indent=2))
        return
    if args.command == "impact-intent-separate":
        manifest = prepare_oracle_separated_package(args.benchmark, args.package_dir, args.catalog)
        print(json.dumps({"status": "prepared", "package_id": manifest["package_id"], "scenario_count": manifest["scenario_count"], "package": str(args.package_dir), "oracle_fields_present_in_model_input": False}, indent=2))
        return
    if args.command == "impact-intent-predict":
        manifest = run_oracle_free_predictions(args.model, args.package_dir, args.output_dir, args.base_url, args.timeout, args.seed, args.max_tokens)
        print(json.dumps({"status": "complete", "scenario_count": manifest["scenario_count"], "model": args.model, "mode": manifest["mode"], "predictions": str(args.output_dir), "oracle_file_read": False, "metrics_generated": False}, indent=2))
        return
    if args.command == "impact-intent-score":
        metrics = score_frozen_predictions(args.package_dir, args.prediction_dir, args.output_dir)
        print(json.dumps({"status": "complete", "scenario_count": metrics["scenario_count"], "model": metrics["model"], "mode": metrics["mode"], "results": str(args.output_dir), "scoring": "offline_oracle_only"}, indent=2))
        return
    if args.command == "impact-intent-baseline-predict":
        manifest = run_oracle_free_baselines(args.package_dir, args.output_dir)
        print(json.dumps({"status": "complete", "scenario_count": manifest["scenario_count"], "modes": manifest["modes"], "predictions": str(args.output_dir), "llm_calls": 0, "oracle_file_read": False, "metrics_generated": False}, indent=2))
        return
    if args.command == "impact-intent-baseline-score":
        metrics = score_frozen_baselines(args.package_dir, args.prediction_dir, args.output_dir)
        print(json.dumps({"status": "complete", "scenario_count": metrics["scenario_count"], "modes": list(metrics["modes"]), "results": str(args.output_dir), "scoring": "offline_oracle_only", "llm_calls": 0}, indent=2))
        return
    if args.command == "impact-intent-heldout-prepare":
        scenarios, benchmark_manifest = prepare_intent_heldout(args.benchmark, args.catalog, args.source_registry, args.seed, args.cases_per_type)
        package_manifest = prepare_oracle_separated_package(args.benchmark, args.package_dir, args.catalog)
        print(json.dumps({
            "status": "frozen", "scenario_count": len(scenarios), "benchmark": str(args.benchmark),
            "benchmark_sha256": benchmark_manifest["benchmark_sha256"], "package": str(args.package_dir),
            "model_input_sha256": package_manifest["model_input_sha256"], "oracle_sha256": package_manifest["oracle_sha256"],
            "prompt_version_frozen": benchmark_manifest["prompt_version_frozen"], "posthoc_tuning_allowed": False,
            "llm_calls": 0,
        }, indent=2))
        return
    if args.command == "impact-intent-scalability":
        summary = run_scalability_benchmark(
            output_dir=args.output_dir,
            design_sizes=tuple(args.design_sizes),
            candidate_counts=tuple(args.candidate_counts),
            fixed_design_size=args.fixed_design_size,
            fixed_candidate_count=args.fixed_candidate_count,
            repetitions=args.repetitions,
            max_depth=args.max_depth,
            seed=args.seed,
            memory_profile=not args.skip_memory_profile,
            full_factorial=args.full_factorial,
        )
        print(json.dumps({
            "status": "complete",
            "benchmark_id": summary["manifest"]["benchmark_id"],
            "configuration_count": summary["manifest"]["configuration_count"],
            "experimental_design": summary["manifest"]["experimental_design"],
            "llm_calls": 0,
            "oracle_loaded": False,
            "results": str(args.output_dir),
        }, indent=2))
        return
    if args.command == "impact-intent-load-prepare":
        manifest = prepare_load_scaling_package(
            args.package_dir, args.graph_nodes, tuple(args.candidate_counts),
            args.trials_per_count, args.seed, args.max_depth,
        )
        print(json.dumps({
            "status": "frozen", "package_id": manifest["package_id"],
            "scenario_count": manifest["scenario_count"], "graph_nodes": manifest["graph_nodes"],
            "candidate_counts": manifest["candidate_counts"], "package": str(args.package_dir),
            "llm_calls": 0, "oracle_fields_present_in_model_inputs": False,
        }, indent=2))
        return
    if args.command == "impact-intent-load-predict":
        manifest = run_load_scaling_predictions(
            args.model, args.package_dir, args.output_dir, args.base_url,
            args.timeout, args.seed, args.max_tokens, args.num_ctx,
        )
        print(json.dumps({
            "status": "complete", "scenario_count": manifest["scenario_count"],
            "model": manifest["model"], "mode": manifest["mode"],
            "num_ctx": manifest["num_ctx"],
            "predictions": str(args.output_dir), "oracle_file_read": False,
            "metrics_generated": False,
        }, indent=2))
        return
    if args.command == "impact-intent-load-score":
        metrics = score_load_scaling_predictions(args.package_dir, args.prediction_dir, args.output_dir)
        print(json.dumps({
            "status": "complete", "scenario_count": metrics["scenario_count"],
            "model": metrics["model"], "mode": metrics["mode"],
            "results": str(args.output_dir), "scoring": "offline_oracle_only",
        }, indent=2))
        return
    if args.command == "impact-intent-topology-prepare":
        manifest = prepare_topology_package(args.package_dir, args.cases_per_type, args.seed, args.max_depth)
        print(json.dumps({
            "status": "frozen", "package_id": manifest["package_id"],
            "scenario_count": manifest["scenario_count"], "representations": manifest["representations"],
            "package": str(args.package_dir), "llm_calls": 0,
            "oracle_fields_present_in_model_inputs": False,
        }, indent=2))
        return
    if args.command == "impact-intent-topology-predict":
        manifest = run_topology_predictions(
            args.model, args.representation, args.package_dir, args.output_dir,
            args.base_url, args.timeout, args.seed, args.max_tokens, args.num_ctx,
        )
        print(json.dumps({
            "status": "complete", "scenario_count": manifest["scenario_count"],
            "model": manifest["model"], "representation": manifest["representation"],
            "mode": manifest["mode"], "num_ctx": manifest["num_ctx"],
            "predictions": str(args.output_dir), "oracle_file_read": False,
            "metrics_generated": False,
        }, indent=2))
        return
    if args.command == "impact-intent-topology-score":
        metrics = score_topology_predictions(args.package_dir, args.prediction_dir, args.output_dir)
        print(json.dumps({
            "status": "complete", "scenario_count": metrics["scenario_count"],
            "model": metrics["model"], "representation": metrics["representation"],
            "mode": metrics["mode"], "results": str(args.output_dir),
            "scoring": "offline_oracle_only",
        }, indent=2))
        return
    if args.command == "impact-intent-gate-prepare":
        manifest = prepare_gate_package(args.package_dir, args.cases_per_type, args.seed, args.max_depth)
        print(json.dumps({"status": "frozen", "package_id": manifest["package_id"], "scenario_count": manifest["scenario_count"], "gate_spec_sha256": manifest["gate_spec_sha256"], "package": str(args.package_dir), "llm_calls": 0, "oracle_fields_present_in_model_inputs": False}, indent=2))
        return
    if args.command == "impact-intent-gate-predict":
        manifest = run_gate_predictions(args.model, args.package_dir, args.output_dir, args.base_url, args.timeout, args.seed, args.max_tokens, args.num_ctx)
        print(json.dumps({"status": "complete", "scenario_count": manifest["scenario_count"], "model": manifest["model"], "gate_spec_sha256": manifest["gate_spec_sha256"], "num_ctx": manifest["num_ctx"], "predictions": str(args.output_dir), "oracle_file_read": False, "metrics_generated": False}, indent=2))
        return
    if args.command == "impact-intent-gate-score":
        metrics = score_gate_predictions(args.package_dir, args.prediction_dir, args.output_dir)
        print(json.dumps({"status": "complete", "scenario_count": metrics["scenario_count"], "model": metrics["model"], "results": str(args.output_dir), "scoring": "offline_oracle_only"}, indent=2))
        return
    if args.command == "impact-intent-rich-load-prepare":
        manifest = prepare_rich_load_scaling_package(
            args.package_dir, args.graph_nodes, tuple(args.candidate_counts),
            args.trials_per_count, args.seed, args.max_depth,
        )
        print(json.dumps({
            "status": "frozen", "package_id": manifest["package_id"],
            "scenario_count": manifest["scenario_count"], "graph_nodes": manifest["graph_nodes"],
            "candidate_counts": manifest["candidate_counts"],
            "representations": manifest["representations"],
            "package": str(args.package_dir), "llm_calls": 0,
        }, indent=2))
        return
    if args.command == "impact-intent-rich-load-audit":
        audit = audit_rich_load_prompts(
            args.package_dir, args.output_dir, args.representation,
            args.num_ctx, args.max_tokens, args.assumed_chars_per_token,
        )
        print(json.dumps({
            "status": "complete", "scenario_count": audit["scenario_count"],
            "representation": audit["representation"], "num_ctx": audit["num_ctx"],
            "all_fit_context": audit["all_fit_context"], "results": str(args.output_dir),
            "llm_calls": 0,
        }, indent=2))
        return
    if args.command == "impact-intent-rich-load-predict":
        manifest = run_rich_load_predictions(
            args.model, args.representation, args.package_dir, args.output_dir,
            args.base_url, args.timeout, args.seed, args.max_tokens, args.num_ctx,
        )
        print(json.dumps({
            "status": "complete", "scenario_count": manifest["scenario_count"],
            "model": manifest["model"], "mode": manifest["mode"],
            "representation": manifest["representation"], "num_ctx": manifest["num_ctx"],
            "predictions": str(args.output_dir), "oracle_file_read": False,
            "metrics_generated": False,
        }, indent=2))
        return
    if args.command == "impact-intent-rich-load-score":
        metrics = score_rich_load_predictions(args.package_dir, args.prediction_dir, args.output_dir)
        print(json.dumps({
            "status": "complete", "scenario_count": metrics["scenario_count"],
            "model": metrics["model"], "mode": metrics["mode"],
            "representation": metrics["representation"],
            "results": str(args.output_dir), "scoring": "offline_oracle_only",
        }, indent=2))
        return
    if args.command == "impact-intent-controlled-prepare":
        manifest = prepare_controlled_scaling_package(
            args.package_dir, args.graph_nodes, tuple(args.candidate_counts), args.seed, args.max_depth,
        )
        print(json.dumps({
            "status": "frozen", "package_id": manifest["package_id"],
            "scenario_count": manifest["scenario_count"],
            "selection_scenarios": manifest["selection_scenario_count"],
            "abstention_scenarios": manifest["abstention_scenario_count"],
            "candidate_counts": manifest["candidate_counts"],
            "planned_total_llm_calls": manifest["planned_total_llm_calls"],
            "package": str(args.package_dir), "llm_calls": 0,
        }, indent=2))
        return
    if args.command == "impact-intent-controlled-audit":
        audit = audit_controlled_prompts(
            args.package_dir, args.output_dir, args.num_ctx, args.max_tokens, args.assumed_chars_per_token,
        )
        print(json.dumps({
            "status": "complete", "scenario_count": audit["scenario_count"],
            "num_ctx": audit["num_ctx"], "all_fit_context": audit["all_fit_context"],
            "results": str(args.output_dir), "llm_calls": 0, "oracle_file_read": False,
        }, indent=2))
        return
    if args.command == "impact-intent-controlled-predict":
        manifest = run_controlled_predictions(
            args.model, args.package_dir, args.output_dir, args.base_url,
            args.timeout, args.seed, args.max_tokens, args.num_ctx,
        )
        print(json.dumps({
            "status": "complete", "scenario_count": manifest["scenario_count"],
            "model": manifest["model"], "mode": manifest["mode"], "num_ctx": manifest["num_ctx"],
            "predictions": str(args.output_dir), "oracle_file_read": False,
            "metrics_generated": False, "gate_applied": False,
        }, indent=2))
        return
    if args.command == "impact-intent-controlled-score":
        metrics = score_controlled_predictions(args.package_dir, args.prediction_dir, args.output_dir)
        print(json.dumps({
            "status": "complete", "scenario_count": metrics["scenario_count"],
            "model": metrics["model"], "mode": metrics["mode"],
            "results": str(args.output_dir), "scoring": "offline_oracle_only",
            "selection_and_abstention_metrics_separate": True,
        }, indent=2))
        return
    if args.command == "impact-intent-comprehensive-prepare":
        manifest = prepare_comprehensive_package(args.package_dir, tuple(args.candidate_counts), tuple(args.graph_sizes), args.seed, args.max_depth)
        print(json.dumps({"status":"frozen","package_id":manifest["package_id"],"scenario_count":manifest["scenario_count"],"selection_scenarios":manifest["selection_scenario_count"],"abstention_scenarios":manifest["abstention_scenario_count"],"candidate_counts":manifest["candidate_counts"],"graph_sizes":manifest["graph_sizes"],"planned_total_llm_calls":manifest["planned_total_llm_calls"],"package":str(args.package_dir),"llm_calls":0}, indent=2))
        return
    if args.command == "impact-intent-comprehensive-audit":
        audit = audit_comprehensive_prompts(args.package_dir,args.output_dir,args.num_ctx,args.max_tokens,args.assumed_chars_per_token)
        print(json.dumps({"status":"complete","scenario_count":audit["scenario_count"],"all_fit_context":audit["all_fit_context"],"results":str(args.output_dir),"llm_calls":0,"oracle_file_read":False}, indent=2))
        return
    if args.command == "impact-intent-comprehensive-predict":
        manifest = run_comprehensive_predictions(args.model,args.package_dir,args.output_dir,args.base_url,args.timeout,args.seed,args.max_tokens,args.num_ctx)
        print(json.dumps({"status":"complete","scenario_count":manifest["scenario_count"],"model":manifest["model"],"num_ctx":manifest["num_ctx"],"predictions":str(args.output_dir),"oracle_file_read":False,"metrics_generated":False,"derived_gate_llm_calls":0}, indent=2))
        return
    if args.command == "impact-intent-comprehensive-score":
        metrics = score_comprehensive_predictions(args.package_dir,args.prediction_dir,args.output_dir,not args.skip_graph_replay)
        print(json.dumps({"status":"complete","scenario_count":metrics["scenario_count"],"model":metrics["model"],"results":str(args.output_dir),"scoring":"offline_oracle_only"}, indent=2))
        return
    if args.command == "impact-intent-semantic-prepare":
        manifest = prepare_semantic_package(args.package_dir,args.seed,args.max_depth,tuple(args.graph_sizes))
        print(json.dumps({"status":"frozen","package_id":manifest["package_id"],"scenario_count":manifest["scenario_count"],"candidate_counts":manifest["candidate_counts"],"semantic_families":manifest["semantic_families"],"planned_total_llm_calls":manifest["planned_total_llm_calls"],"llm_calls":0},indent=2))
        return
    if args.command == "impact-intent-semantic-audit":
        audit = audit_semantic_prompts(args.package_dir,args.output_dir,args.num_ctx,args.max_tokens)
        print(json.dumps({"status":"complete",**audit,"results":str(args.output_dir)},indent=2))
        return
    if args.command == "impact-intent-semantic-predict":
        manifest = run_semantic_predictions(args.model,args.package_dir,args.output_dir,args.base_url,args.timeout,args.seed,args.max_tokens,args.num_ctx)
        print(json.dumps({"status":"complete","scenario_count":manifest["scenario_count"],"model":manifest["model"],"predictions":str(args.output_dir),"oracle_file_read":False},indent=2))
        return
    if args.command == "impact-intent-semantic-score":
        metrics = score_semantic_predictions(args.package_dir,args.prediction_dir,args.output_dir)
        print(json.dumps({"status":"complete","scenario_count":metrics["scenario_count"],"model":metrics["model"],"results":str(args.output_dir),"scoring":"offline_oracle_only"},indent=2))
        return
    if args.command == "llm-experiment":
        if not args.benchmark.exists():
            raise FileNotFoundError(f"Benchmark not found: {args.benchmark}. Run 'aeroecad generate' first.")
        summary = run_llm_experiment(read_jsonl(args.benchmark), load_catalog(args.catalog), args.models, args.modes, args.profile, args.output_dir, args.base_url, args.timeout, args.seed, args.max_tokens, args.benchmark)
        print(json.dumps({"status": "complete", "profile": args.profile, "scenario_count": summary["scenario_count"], "models": args.models, "modes": args.modes, "results": str(args.output_dir)}, indent=2))
        return
    scenarios = generate_benchmark(args.seed, args.cases_per_rule, args.clean_cases, args.mixed_cases)
    write_jsonl(scenarios, args.benchmark_out)
    manifest = {
        "benchmark": args.benchmark_out.name, "sha256": hashlib.sha256(args.benchmark_out.read_bytes()).hexdigest(),
        "seed": args.seed, "scenario_count": len(scenarios), "ground_truth_violation_count": sum(len(item["ground_truth"]) for item in scenarios),
        "cases_per_rule": args.cases_per_rule, "clean_cases": args.clean_cases, "mixed_cases": args.mixed_cases,
    }
    manifest_path = args.benchmark_out.with_name("manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if args.command == "generate":
        print(json.dumps({"scenario_count": len(scenarios), "benchmark": str(args.benchmark_out), "manifest": str(manifest_path)}, indent=2))
        return
    catalog = load_catalog(args.catalog)
    full_metrics, full_report = evaluate(scenarios, catalog, "full")
    retrieval_metrics, retrieval_report = evaluate(scenarios, catalog, "retrieval_guided")
    categories = Counter(scenario["category"] for scenario in scenarios)
    summary = {
        "prototype": "AeroECAD-Agent", "version": "0.2.0",
        "configuration": {"seed": args.seed, "cases_per_rule": args.cases_per_rule, "clean_cases": args.clean_cases, "mixed_cases": args.mixed_cases},
        "dataset": {"scenario_count": len(scenarios), "categories": dict(sorted(categories.items())), "synthetic": True, "rule_count": len(catalog["rules"])},
        "modes": {"full": full_metrics, "retrieval_guided": retrieval_metrics},
        "interpretation": "Preliminary results validate execution within the encoded fictional rule scope; they do not establish certification or proprietary-data performance.",
    }
    save_results(summary, retrieval_report or full_report, args.output_dir)
    print(json.dumps({"benchmark": str(args.benchmark_out), "results": str(args.output_dir), "modes": {name: {key: value for key, value in metrics.items() if key in {"precision", "recall", "f1", "citation_correctness", "traceability_completeness"}} for name, metrics in summary["modes"].items()}}, indent=2))


if __name__ == "__main__":
    main()
