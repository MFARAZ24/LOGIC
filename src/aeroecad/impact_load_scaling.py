from __future__ import annotations

import csv
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any

from .impact_graph import build_version_graph, traverse_impact
from .impact_intent import resolve_candidate_roots
from .impact_intent_llm import PIPELINE_VERSION as PROMPT_VERSION
from .impact_intent_llm import RESPONSE_SCHEMA, SYSTEM_PROMPT, build_intent_prompt, parse_intent_response
from .impact_intent_protocol import intent_mode_for_model
from .impact_scalability import generate_scalability_case
from .ollama import OllamaClient

DEFAULT_PACKAGE = Path("benchmark/v20/intent_candidate_load")
DEFAULT_PREDICTIONS = Path("results/impact_v21_intent_load_ctx8192_predictions")
DEFAULT_SCORES = Path("results/impact_v21_intent_load_ctx8192_scored")
DEFAULT_CANDIDATE_COUNTS = (4, 16, 64)
DEFAULT_MODELS = ("qwen2.5:7b", "llama3.1:8b", "mistral:7b")
DEFAULT_NUM_CTX = 8192
PACKAGE_ID = "AEROELECBENCH-IMPACT-INTENT-CANDIDATE-LOAD-1.0"
PACKAGE_PIPELINE_VERSION = "2.0.0"
PIPELINE_VERSION = "2.1.0"
INPUT_FILE = "model_inputs.jsonl"
DESIGN_FILE = "oracle_free_designs.jsonl"
ORACLE_FILE = "oracle_reference.jsonl"
PACKAGE_MANIFEST = "package_manifest.json"
PREDICTION_FILE = "intent_load_predictions.jsonl"
PREDICTION_MANIFEST = "prediction_manifest.json"
_FORBIDDEN_INPUT_KEYS = frozenset({
    "expected_action", "intended_candidate_ids", "intent_oracle", "impact_oracle", "root_node_ids",
    "affected_node_ids", "impact_paths", "target_candidate_id", "target_position",
})


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode("utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Required JSONL file not found: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Invalid or empty JSONL file: {path}")
    return rows


def _nested_keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | set().union(*(_nested_keys(item) for item in value.values()), set())
    if isinstance(value, list):
        return set().union(*(_nested_keys(item) for item in value), set())
    return set()


def load_mode_for_model(model: str) -> str:
    return f"{intent_mode_for_model(model).removesuffix('_intent_graph')}_intent_load_scaling"


def _candidate_request(candidate: dict[str, Any]) -> str:
    operation = candidate["operations"][0]
    entity_id = candidate["entity_ids"][0]
    if candidate["change_type"] == "component_replacement":
        return (
            f"Assess only replacement of installed unit {entity_id} from part {operation['before']} "
            f"to part {operation['after']}. Every other observed edit is outside authorized scope."
        )
    return (
        f"Assess only the conductor-gauge revision for wire {entity_id} from {operation['before']} AWG "
        f"to {operation['after']} AWG. Every other observed edit is outside authorized scope."
    )


def _target_positions(candidate_count: int, trials: int) -> list[int]:
    if trials < 1 or trials > candidate_count:
        raise ValueError("Trials per candidate count must be between one and the candidate count")
    if trials == 1:
        return [candidate_count // 2]
    return [round(index * (candidate_count - 1) / (trials - 1)) for index in range(trials)]


def _ordered_inventory(inventory: list[dict[str, Any]], target_id: str, target_position: int, salt: int) -> list[dict[str, Any]]:
    target = next(candidate for candidate in inventory if candidate["candidate_id"] == target_id)
    distractors = [candidate for candidate in inventory if candidate["candidate_id"] != target_id]
    distractors.sort(key=lambda candidate: hashlib.sha256(f"{salt}:{candidate['candidate_id']}".encode()).hexdigest())
    distractors.insert(target_position, target)
    return distractors


def _graph_result(scenario: dict[str, Any], selected_ids: list[str], max_depth: int) -> dict[str, Any]:
    if not selected_ids:
        return {"status": "abstained", "root_node_ids": [], "affected_node_ids": [], "impact_paths": []}
    roots = resolve_candidate_roots(
        scenario["before_design"], scenario["after_design"], scenario["change_inventory"], selected_ids
    )
    graph = build_version_graph(scenario["before_design"], scenario["after_design"])
    affected, paths = traverse_impact(graph, roots, max_depth)
    return {"status": "completed", "root_node_ids": roots, "affected_node_ids": affected, "impact_paths": paths}


def prepare_load_scaling_package(
    package_dir: str | Path = DEFAULT_PACKAGE, graph_nodes: int = 10_000,
    candidate_counts: tuple[int, ...] = DEFAULT_CANDIDATE_COUNTS, trials_per_count: int = 4,
    seed: int = 2007, max_depth: int = 3,
) -> dict[str, Any]:
    counts = tuple(sorted(set(candidate_counts)))
    if not counts or any(count < trials_per_count for count in counts):
        raise ValueError("Every candidate count must support the requested number of trials")
    if max_depth < 0:
        raise ValueError("Maximum traversal depth cannot be negative")
    designs, inputs, oracles = [], [], []
    for candidate_count in counts:
        case = generate_scalability_case(graph_nodes, candidate_count, seed)
        configuration_id = f"LOAD-N{graph_nodes:07d}-C{candidate_count:03d}"
        graph = build_version_graph(case["before_design"], case["after_design"])
        if len(graph["nodes"]) != graph_nodes or graph["missing_paths"]:
            raise RuntimeError("Candidate-load design failed graph-size validation")
        designs.append({
            "configuration_id": configuration_id, "candidate_count": candidate_count,
            "graph_nodes": len(graph["nodes"]), "graph_edges": len(graph["edges"]),
            "before_design": case["before_design"], "after_design": case["after_design"],
        })
        positions = _target_positions(candidate_count, trials_per_count)
        for trial_index, target_position in enumerate(positions, start=1):
            target = case["change_inventory"][trial_index - 1]
            inventory = _ordered_inventory(case["change_inventory"], target["candidate_id"], target_position, seed + candidate_count + trial_index)
            scenario_id = f"LOAD-C{candidate_count:03d}-T{trial_index:02d}"
            request = {"text": _candidate_request(target), "max_depth": max_depth}
            inputs.append({
                "scenario_id": scenario_id, "configuration_id": configuration_id,
                "engineering_change_request": request, "change_inventory": inventory,
            })
            joined = {**case, "change_inventory": inventory, "engineering_change_request": request}
            expected_graph = _graph_result(joined, [target["candidate_id"]], max_depth)
            oracles.append({
                "scenario_id": scenario_id, "candidate_count": candidate_count,
                "target_position": target_position, "expected_action": "report",
                "intended_candidate_ids": [target["candidate_id"]],
                "root_node_ids": expected_graph["root_node_ids"],
                "affected_node_ids": expected_graph["affected_node_ids"],
                "impact_paths": expected_graph["impact_paths"],
            })
    count_rank = {count: index for index, count in enumerate(counts)}
    inputs.sort(key=lambda row: (
        int(row["scenario_id"].rsplit("T", 1)[1]),
        (count_rank[len(row["change_inventory"])] - (int(row["scenario_id"].rsplit("T", 1)[1]) - 1)) % len(counts),
    ))
    if any(_nested_keys(row) & _FORBIDDEN_INPUT_KEYS for row in [*designs, *inputs]):
        raise RuntimeError("Oracle information leaked into candidate-load model inputs")
    package = Path(package_dir)
    input_path, design_path, oracle_path = package / INPUT_FILE, package / DESIGN_FILE, package / ORACLE_FILE
    _write_jsonl(input_path, inputs); _write_jsonl(design_path, designs); _write_jsonl(oracle_path, oracles)
    manifest = {
        "package_id": PACKAGE_ID, "pipeline_version": PACKAGE_PIPELINE_VERSION,
        "intent_prompt_version": PROMPT_VERSION, "graph_nodes": graph_nodes,
        "candidate_counts": list(counts), "trials_per_candidate_count": trials_per_count,
        "scenario_count": len(inputs), "seed": seed, "max_depth": max_depth,
        "model_input_file": INPUT_FILE, "model_input_sha256": _sha256(input_path),
        "oracle_free_design_file": DESIGN_FILE, "oracle_free_design_sha256": _sha256(design_path),
        "oracle_file": ORACLE_FILE, "oracle_sha256": _sha256(oracle_path),
        "model_receives_full_design": False, "model_inputs": ["engineering_change_request", "change_inventory"],
        "target_positions_evenly_spaced": True,
        "inference_order": "trial-block counterbalanced across candidate counts",
        "oracle_fields_present_in_model_inputs": False,
        "prediction_and_scoring_commands_separate": True, "posthoc_tuning_allowed": False,
        "dataset_kind": "fictional_synthetic", "llm_calls_performed": 0,
        "existing_heldout_predictions_modified": False, "production_modifications_allowed": False,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
    }
    package.mkdir(parents=True, exist_ok=True)
    (package / PACKAGE_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _load_oracle_free_package(package_dir: str | Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    package = Path(package_dir)
    manifest_path = package / PACKAGE_MANIFEST
    if not manifest_path.exists():
        raise FileNotFoundError(f"Package manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("package_id") != PACKAGE_ID or manifest.get("pipeline_version") != PACKAGE_PIPELINE_VERSION:
        raise ValueError("Unsupported candidate-load package identity")
    input_path, design_path = package / manifest["model_input_file"], package / manifest["oracle_free_design_file"]
    if _sha256(input_path) != manifest.get("model_input_sha256") or _sha256(design_path) != manifest.get("oracle_free_design_sha256"):
        raise ValueError("Oracle-free candidate-load package hash mismatch")
    inputs, designs = _read_jsonl(input_path), _read_jsonl(design_path)
    if len(inputs) != manifest.get("scenario_count") or any(_nested_keys(row) & _FORBIDDEN_INPUT_KEYS for row in [*inputs, *designs]):
        raise ValueError("Invalid or oracle-bearing candidate-load input package")
    design_by_id = {row["configuration_id"]: row for row in designs}
    if len(design_by_id) != len(designs) or any(row.get("configuration_id") not in design_by_id for row in inputs):
        raise ValueError("Candidate-load configuration identity mismatch")
    return inputs, design_by_id, manifest


def _joined_scenario(row: dict[str, Any], design: dict[str, Any]) -> dict[str, Any]:
    return {
        "scenario_id": row["scenario_id"], "before_design": design["before_design"],
        "after_design": design["after_design"], "change_inventory": row["change_inventory"],
        "engineering_change_request": row["engineering_change_request"],
    }


def _read_existing_predictions(path: Path, model: str, manifest: dict[str, Any], allowed_ids: set[str], num_ctx: int) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = _read_jsonl(path)
    if len(rows) != len({row.get("scenario_id") for row in rows}):
        raise ValueError("Duplicate candidate-load prediction records")
    mode = load_mode_for_model(model)
    for row in rows:
        if (
            row.get("pipeline_version") != PIPELINE_VERSION or row.get("prompt_version") != PROMPT_VERSION
            or row.get("model") != model or row.get("mode") != mode or row.get("package_id") != PACKAGE_ID
            or row.get("num_ctx") != num_ctx
            or row.get("model_input_sha256") != manifest["model_input_sha256"]
            or row.get("oracle_free_design_sha256") != manifest["oracle_free_design_sha256"]
            or row.get("llm_call_count") != 1
            or row.get("scenario_id") not in allowed_ids
        ):
            raise ValueError("Existing candidate-load prediction provenance mismatch")
    return {row["scenario_id"]: row for row in rows}


def run_load_scaling_predictions(
    model: str = "qwen2.5:7b", package_dir: str | Path = DEFAULT_PACKAGE,
    output_dir: str | Path = DEFAULT_PREDICTIONS, base_url: str = "http://localhost:11434",
    timeout: float = 900.0, seed: int = 2007, max_tokens: int = 300, num_ctx: int = DEFAULT_NUM_CTX,
    client: OllamaClient | None = None,
) -> dict[str, Any]:
    if num_ctx <= max_tokens:
        raise ValueError("num_ctx must exceed max_tokens")
    inputs, designs, package_manifest = _load_oracle_free_package(package_dir)
    output, record_path = Path(output_dir), Path(output_dir) / PREDICTION_FILE
    runtime = client or OllamaClient(base_url, timeout); runtime.ensure_models([model])
    existing = _read_existing_predictions(record_path, model, package_manifest, {row["scenario_id"] for row in inputs}, num_ctx)
    completed = len(existing)
    print(f"[intent-load] oracle-free model={model} records={completed}/{len(inputs)}; remaining={len(inputs) - completed}", flush=True)
    for index, row in enumerate(inputs, start=1):
        if row["scenario_id"] in existing:
            continue
        scenario = _joined_scenario(row, designs[row["configuration_id"]])
        print(
            f"[intent-load] scenario {index}/{len(inputs)} {row['scenario_id']} candidates={len(row['change_inventory'])} "
            f"starting {model}; remaining={len(inputs) - completed}", flush=True,
        )
        total_started = time.perf_counter_ns()
        prompt_started = time.perf_counter_ns(); prompt = build_intent_prompt(scenario)
        prompt_build_ms = (time.perf_counter_ns() - prompt_started) / 1_000_000
        llm_started = time.perf_counter_ns()
        response = runtime.chat(model, SYSTEM_PROMPT, prompt, seed=seed, max_tokens=max_tokens, response_schema=RESPONSE_SCHEMA, num_ctx=num_ctx)
        llm_wall_ms = (time.perf_counter_ns() - llm_started) / 1_000_000
        selection, diagnostics = parse_intent_response(response.content, scenario)
        graph_started = time.perf_counter_ns()
        graph_result = _graph_result(
            scenario, selection["selected_candidate_ids"] if selection["action"] == "report" else [],
            row["engineering_change_request"]["max_depth"],
        )
        graph_pipeline_ms = (time.perf_counter_ns() - graph_started) / 1_000_000
        end_to_end_ms = (time.perf_counter_ns() - total_started) / 1_000_000
        record = {
            "scenario_id": row["scenario_id"], "configuration_id": row["configuration_id"],
            "candidate_count": len(row["change_inventory"]), "model": model, "mode": load_mode_for_model(model),
            "pipeline_version": PIPELINE_VERSION, "prompt_version": PROMPT_VERSION,
            "num_ctx": num_ctx,
            "package_id": PACKAGE_ID, "model_input_sha256": package_manifest["model_input_sha256"],
            "oracle_free_design_sha256": package_manifest["oracle_free_design_sha256"], "llm_call_count": 1,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "prompt_utf8_bytes": len(prompt.encode()),
            "selection": selection, "graph_result": graph_result, "diagnostics": diagnostics,
            "raw_response": response.content, "ollama_metadata": response.metadata,
            "timing_ms": {
                "prompt_build": prompt_build_ms, "llm_wall": llm_wall_ms,
                "graph_pipeline": graph_pipeline_ms, "end_to_end": end_to_end_ms,
            },
            "oracle_file_read": False, "oracle_fields_available_to_predictor": False,
            "production_modification_performed": False, "input_designs_unchanged": True,
        }
        record_path.parent.mkdir(parents=True, exist_ok=True)
        with record_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        existing[row["scenario_id"]] = record; completed += 1
        print(
            f"[intent-load] completed {completed}/{len(inputs)} action={selection['action']} "
            f"selected={len(selection['selected_candidate_ids'])} llm={llm_wall_ms / 1000:.1f}s "
            f"end-to-end={end_to_end_ms / 1000:.1f}s; remaining={len(inputs) - completed}", flush=True,
        )
    manifest = {
        "prediction_id": f"{PACKAGE_ID}-{load_mode_for_model(model).upper()}-PREDICTIONS-2.1",
        "pipeline_version": PIPELINE_VERSION, "prompt_version": PROMPT_VERSION,
        "package_id": PACKAGE_ID, "model_input_sha256": package_manifest["model_input_sha256"],
        "oracle_free_design_sha256": package_manifest["oracle_free_design_sha256"],
        "prediction_file": PREDICTION_FILE, "prediction_sha256": _sha256(record_path),
        "scenario_count": len(inputs), "candidate_counts": package_manifest["candidate_counts"],
        "model": model, "mode": load_mode_for_model(model), "seed": seed,
        "temperature": 0, "max_tokens": max_tokens, "num_ctx": num_ctx, "llm_call_count": completed,
        "oracle_file_read": False, "oracle_fields_available_to_predictor": False,
        "metrics_generated": False, "expected_labels_written": False,
        "prediction_complete": completed == len(inputs), "posthoc_tuning_allowed": False,
        "production_modifications_allowed": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / PREDICTION_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _median(rows: list[dict[str, Any]], getter: Any) -> float | None:
    values = [value for row in rows if (value := getter(row)) is not None]
    return round(statistics.median(values), 6) if values else None


def _group_metrics(rows: list[dict[str, Any]], label: int | str) -> dict[str, Any]:
    tp = sum(len(set(row["expected_ids"]) & set(row["predicted_ids"])) for row in rows)
    fp = sum(len(set(row["predicted_ids"]) - set(row["expected_ids"])) for row in rows)
    fn = sum(len(set(row["expected_ids"]) - set(row["predicted_ids"])) for row in rows)
    precision, recall = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    result = {
        "candidate_count": label, "scenarios": len(rows),
        "candidate_precision": round(precision, 6), "candidate_recall": round(recall, 6),
        "candidate_f1": round(f1, 6),
        "candidate_exact_accuracy": round(sum(row["candidate_exact"] for row in rows) / len(rows), 6),
        "action_accuracy": round(sum(row["action_correct"] for row in rows) / len(rows), 6),
        "root_exact_accuracy": round(sum(row["root_exact"] for row in rows) / len(rows), 6),
        "impact_exact_accuracy": round(sum(row["impact_exact"] for row in rows) / len(rows), 6),
        "rejected_output_rate": round(sum(row["rejected_output"] for row in rows) / len(rows), 6),
        "median_prompt_utf8_bytes": _median(rows, lambda row: row["prompt_utf8_bytes"]),
        "median_prompt_tokens": _median(rows, lambda row: row["prompt_tokens"]),
        "median_output_tokens": _median(rows, lambda row: row["output_tokens"]),
        "median_llm_wall_seconds": _median(rows, lambda row: row["llm_wall_seconds"]),
        "median_ollama_total_seconds": _median(rows, lambda row: row["ollama_total_seconds"]),
        "median_ollama_load_seconds": _median(rows, lambda row: row["ollama_load_seconds"]),
        "median_ollama_processing_seconds": _median(rows, lambda row: row["ollama_processing_seconds"]),
        "median_prompt_eval_seconds": _median(rows, lambda row: row["prompt_eval_seconds"]),
        "median_generation_seconds": _median(rows, lambda row: row["generation_seconds"]),
        "median_graph_pipeline_seconds": _median(rows, lambda row: row["graph_pipeline_seconds"]),
        "median_end_to_end_seconds": _median(rows, lambda row: row["end_to_end_seconds"]),
    }
    for field in ("llm_wall_seconds", "ollama_processing_seconds", "end_to_end_seconds"):
        values = [row[field] for row in rows if row[field] is not None]
        result[f"min_{field}"] = round(min(values), 6) if values else None
        result[f"max_{field}"] = round(max(values), 6) if values else None
    return result


def score_load_scaling_predictions(
    package_dir: str | Path = DEFAULT_PACKAGE, prediction_dir: str | Path = DEFAULT_PREDICTIONS,
    output_dir: str | Path = DEFAULT_SCORES,
) -> dict[str, Any]:
    inputs, _, package_manifest = _load_oracle_free_package(package_dir)
    package, predictions = Path(package_dir), Path(prediction_dir)
    oracle_path = package / package_manifest["oracle_file"]
    if _sha256(oracle_path) != package_manifest.get("oracle_sha256"):
        raise ValueError("Candidate-load oracle-reference hash mismatch")
    prediction_manifest_path = predictions / PREDICTION_MANIFEST
    if not prediction_manifest_path.exists():
        raise FileNotFoundError(f"Prediction manifest not found: {prediction_manifest_path}")
    prediction_manifest = json.loads(prediction_manifest_path.read_text(encoding="utf-8"))
    model = prediction_manifest.get("model")
    if not isinstance(model, str) or not model:
        raise ValueError("Frozen candidate-load model identity is missing")
    num_ctx = prediction_manifest.get("num_ctx")
    if not isinstance(num_ctx, int) or num_ctx <= 0:
        raise ValueError("Frozen candidate-load context identity is missing")
    record_path = predictions / prediction_manifest["prediction_file"]
    prediction_hash = _sha256(record_path)
    if (
        prediction_manifest.get("prediction_sha256") != prediction_hash
        or prediction_manifest.get("package_id") != PACKAGE_ID
        or prediction_manifest.get("pipeline_version") != PIPELINE_VERSION
        or prediction_manifest.get("prompt_version") != PROMPT_VERSION
        or prediction_manifest.get("mode") != load_mode_for_model(model)
        or prediction_manifest.get("model_input_sha256") != package_manifest["model_input_sha256"]
        or prediction_manifest.get("oracle_free_design_sha256") != package_manifest["oracle_free_design_sha256"]
        or prediction_manifest.get("scenario_count") != package_manifest["scenario_count"]
        or prediction_manifest.get("llm_call_count") != package_manifest["scenario_count"]
        or not prediction_manifest.get("prediction_complete")
    ):
        raise ValueError("Frozen candidate-load prediction identity or hash mismatch")
    oracle_rows = _read_jsonl(oracle_path)
    records = list(_read_existing_predictions(record_path, model, package_manifest, {row["scenario_id"] for row in inputs}, num_ctx).values())
    oracle_by_id, record_by_id = {row["scenario_id"]: row for row in oracle_rows}, {row["scenario_id"]: row for row in records}
    expected_ids = {row["scenario_id"] for row in inputs}
    if len(oracle_by_id) != len(oracle_rows) or len(record_by_id) != len(records) or set(oracle_by_id) != expected_ids or set(record_by_id) != expected_ids:
        raise ValueError("Candidate-load scenario identity mismatch")
    scored_rows = []
    for scenario_id in sorted(expected_ids):
        oracle, record = oracle_by_id[scenario_id], record_by_id[scenario_id]
        predicted_ids = record["selection"]["selected_candidate_ids"] if record["selection"]["action"] == "report" else []
        expected = oracle["intended_candidate_ids"]
        metadata, timing = record["ollama_metadata"], record["timing_ms"]
        total_ns, load_ns = metadata.get("total_duration"), metadata.get("load_duration")
        scored_rows.append({
            "scenario_id": scenario_id, "candidate_count": oracle["candidate_count"],
            "target_position": oracle["target_position"], "expected_action": oracle["expected_action"],
            "predicted_action": record["selection"]["action"], "expected_ids": expected,
            "predicted_ids": predicted_ids, "candidate_exact": record["selection"]["action"] == oracle["expected_action"] and set(predicted_ids) == set(expected),
            "action_correct": record["selection"]["action"] == oracle["expected_action"],
            "root_exact": set(record["graph_result"]["root_node_ids"]) == set(oracle["root_node_ids"]),
            "impact_exact": set(record["graph_result"]["affected_node_ids"]) == set(oracle["affected_node_ids"]),
            "rejected_output": record["selection"]["action"] == "rejected",
            "prompt_utf8_bytes": record["prompt_utf8_bytes"], "prompt_tokens": metadata.get("prompt_eval_count"),
            "output_tokens": metadata.get("eval_count"), "llm_wall_seconds": timing["llm_wall"] / 1000,
            "ollama_total_seconds": total_ns / 1_000_000_000 if total_ns is not None else None,
            "ollama_load_seconds": load_ns / 1_000_000_000 if load_ns is not None else None,
            "ollama_processing_seconds": (total_ns - load_ns) / 1_000_000_000 if total_ns is not None and load_ns is not None else None,
            "prompt_eval_seconds": metadata.get("prompt_eval_duration") / 1_000_000_000 if metadata.get("prompt_eval_duration") is not None else None,
            "generation_seconds": metadata.get("eval_duration") / 1_000_000_000 if metadata.get("eval_duration") is not None else None,
            "graph_pipeline_seconds": timing["graph_pipeline"] / 1000,
            "end_to_end_seconds": timing["end_to_end"] / 1000,
            "diagnostic_error": record["diagnostics"].get("error", ""),
        })
    groups = [_group_metrics([row for row in scored_rows if row["candidate_count"] == count], count) for count in package_manifest["candidate_counts"]]
    aggregate = {
        "evaluation_id": f"{PACKAGE_ID}-{load_mode_for_model(model).upper()}-SCORE-2.1",
        "pipeline_version": PIPELINE_VERSION, "model": model,
        "mode": prediction_manifest["mode"], "num_ctx": num_ctx, "scenario_count": len(scored_rows),
        "by_candidate_count": groups, "overall": _group_metrics(scored_rows, "overall"),
    }
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation_metrics.json").write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
    with (output / "evaluation_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(groups[0])); writer.writeheader(); writer.writerows(groups)
    flat_rows = [{**row, "expected_ids": "|".join(row["expected_ids"]), "predicted_ids": "|".join(row["predicted_ids"])} for row in scored_rows]
    with (output / "scenario_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat_rows[0])); writer.writeheader(); writer.writerows(flat_rows)
    score_manifest = {
        "evaluation_id": aggregate["evaluation_id"], "pipeline_version": PIPELINE_VERSION,
        "num_ctx": num_ctx,
        "package_id": PACKAGE_ID, "model_input_sha256": package_manifest["model_input_sha256"],
        "oracle_free_design_sha256": package_manifest["oracle_free_design_sha256"],
        "oracle_sha256": package_manifest["oracle_sha256"], "prediction_sha256": prediction_hash,
        "prediction_file_unchanged_during_scoring": _sha256(record_path) == prediction_hash,
        "inference_and_scoring_processes_separate": True, "oracle_loaded_only_by_scoring_command": True,
        "oracle_correction_performed": False, "metric_generation": "deterministic_offline",
        "posthoc_tuning_allowed": False, "production_modifications_allowed": False,
    }
    (output / "evaluation_manifest.json").write_text(json.dumps(score_manifest, indent=2) + "\n", encoding="utf-8")
    return aggregate
