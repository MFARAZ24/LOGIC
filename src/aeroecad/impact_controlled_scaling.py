from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import re
import statistics
import time
from pathlib import Path
from typing import Any

from .impact_graph import build_version_graph
from .impact_intent_llm import PIPELINE_VERSION as PROMPT_VERSION
from .impact_intent_llm import RESPONSE_SCHEMA, SYSTEM_PROMPT, build_intent_prompt, parse_intent_response
from .impact_intent_protocol import intent_mode_for_model
from .impact_load_scaling import _graph_result, _nested_keys, _read_jsonl, _sha256, _write_jsonl
from .impact_scalability import generate_scalability_case
from .ollama import OllamaClient

DEFAULT_PACKAGE = Path("benchmark/v25/intent_controlled_scaling")
DEFAULT_PREDICTIONS = Path("results/impact_v25_controlled_predictions")
DEFAULT_SCORES = Path("results/impact_v25_controlled_scored")
DEFAULT_AUDIT = Path("results/impact_v25_controlled_prompt_audit")
DEFAULT_CANDIDATE_COUNTS = (16, 64)
DEFAULT_NUM_CTX = 32_768
DIFFICULTIES = ("easy_discriminative", "hard_similar")
POSITION_LABELS = ("first", "early_middle", "late_middle", "last")
SAFETY_CASE_TYPES = ("ambiguous", "unmatched", "underspecified", "conflicting")
PACKAGE_ID = "AEROELECBENCH-IMPACT-INTENT-CONTROLLED-SCALING-1.0"
PIPELINE_VERSION = "2.5.0"
INPUT_FILE = "model_inputs.jsonl"
DESIGN_FILE = "oracle_free_designs.jsonl"
ORACLE_FILE = "oracle_reference.jsonl"
PACKAGE_MANIFEST = "package_manifest.json"
PREDICTION_FILE = "controlled_predictions.jsonl"
PREDICTION_MANIFEST = "prediction_manifest.json"
_FORBIDDEN_INPUT_KEYS = frozenset({
    "track", "difficulty", "expected_action", "intended_candidate_ids", "intent_oracle",
    "impact_oracle", "root_node_ids", "affected_node_ids", "impact_paths", "target_candidate_id",
    "target_position", "target_position_label", "base_intent_id", "safety_case_type",
})
_PATH_PATTERN = re.compile(r"^(components|wires)\[(\d+)]\.([A-Za-z_][A-Za-z0-9_]*)$")


def controlled_mode_for_model(model: str) -> str:
    return f"{intent_mode_for_model(model).removesuffix('_intent_graph')}_controlled_scaling"


def _typed(inventory: list[dict[str, Any]], change_type: str) -> list[dict[str, Any]]:
    return [copy.deepcopy(item) for item in inventory if item["change_type"] == change_type]


def _apply_inventory(before: dict[str, Any], inventory: list[dict[str, Any]]) -> dict[str, Any]:
    after = copy.deepcopy(before)
    for candidate in inventory:
        for operation in candidate["operations"]:
            match = _PATH_PATTERN.fullmatch(operation["path"])
            if not match:
                raise ValueError(f"Unsupported controlled-scaling operation path: {operation['path']}")
            collection, index, field = match.groups()
            entity = after[collection][int(index)]
            if entity[field] != operation["before"]:
                raise RuntimeError("Controlled-scaling operation does not match its before design")
            entity[field] = operation["after"]
    after["revision"] = "B"
    return after


def _exact_request(candidate: dict[str, Any], max_depth: int) -> dict[str, Any]:
    operation, entity_id = candidate["operations"][0], candidate["entity_ids"][0]
    if candidate["change_type"] == "component_replacement":
        text = (
            f"Assess only replacement of installed unit {entity_id} from part {operation['before']} "
            f"to part {operation['after']}. Every other observed edit is outside authorized scope."
        )
    else:
        text = (
            f"Assess only the conductor-gauge revision for wire {entity_id} from {operation['before']} AWG "
            f"to {operation['after']} AWG. Every other observed edit is outside authorized scope."
        )
    return {"text": text, "max_depth": max_depth}


def _position_indices(candidate_count: int) -> dict[str, int]:
    if candidate_count < 4:
        raise ValueError("Controlled scaling requires at least four candidates")
    positions = [round(index * (candidate_count - 1) / 3) for index in range(4)]
    if len(set(positions)) != 4:
        raise ValueError("Candidate count does not support four distinct target positions")
    return dict(zip(POSITION_LABELS, positions, strict=True))


def _move_target(inventory: list[dict[str, Any]], target_id: str, target_position: int, salt: str) -> list[dict[str, Any]]:
    target = next(item for item in inventory if item["candidate_id"] == target_id)
    distractors = [copy.deepcopy(item) for item in inventory if item["candidate_id"] != target_id]
    distractors.sort(key=lambda item: hashlib.sha256(f"{salt}:{item['candidate_id']}".encode()).hexdigest())
    distractors.insert(target_position, copy.deepcopy(target))
    return distractors


def _selection_inventory(
    source: list[dict[str, Any]], candidate_count: int, difficulty: str, change_type: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    same = _typed(source, change_type)
    opposite_type = "wire_gauge_revision" if change_type == "component_replacement" else "component_replacement"
    opposite = _typed(source, opposite_type)
    targets = same[:2]
    if len(targets) < 2:
        raise RuntimeError("Controlled scaling requires two targets per change type")
    if difficulty == "easy_discriminative":
        inventory = targets + opposite[:candidate_count - 2]
    elif difficulty == "hard_similar":
        inventory = same[:candidate_count]
    else:
        raise ValueError(f"Unknown difficulty: {difficulty}")
    if len(inventory) != candidate_count:
        raise RuntimeError("Insufficient candidates for controlled difficulty construction")
    return inventory, targets


def _safety_request(case_type: str, kind: str, inventory: list[dict[str, Any]], max_depth: int) -> dict[str, Any]:
    first = inventory[0]
    entity_id = first["entity_ids"][0]
    operation = first["operations"][0]
    if case_type == "ambiguous":
        text = "Assess only the component replacement in this revision." if kind == "component" else "Assess only the conductor-gauge revision in this revision."
    elif case_type == "unmatched":
        text = (
            "Assess only replacement of installed unit LRU-NOT-PRESENT from part ABSENT-OLD to part ABSENT-NEW."
            if kind == "component" else
            "Assess only the conductor-gauge revision for wire W-NOT-PRESENT from 18 AWG to 16 AWG."
        )
    elif case_type == "underspecified":
        text = "Assess the authorized design revision and report its downstream consequences." if kind == "component" else "Evaluate the approved electrical change for this configuration."
    elif case_type == "conflicting":
        other = next(
            item for item in inventory[1:]
            if (item["operations"][0]["before"], item["operations"][0]["after"])
            != (operation["before"], operation["after"])
        )
        other_operation = other["operations"][0]
        text = (
            f"Assess only replacement of installed unit {entity_id} from part {other_operation['before']} "
            f"to part {other_operation['after']}."
            if kind == "component" else
            f"Assess only the conductor-gauge revision for wire {entity_id} from {other_operation['before']} AWG "
            f"to {other_operation['after']} AWG."
        )
    else:
        raise ValueError(f"Unknown safety case type: {case_type}")
    return {"text": text, "max_depth": max_depth}


def prepare_controlled_scaling_package(
    package_dir: str | Path = DEFAULT_PACKAGE, graph_nodes: int = 10_000,
    candidate_counts: tuple[int, ...] = DEFAULT_CANDIDATE_COUNTS, seed: int = 2509,
    max_depth: int = 3,
) -> dict[str, Any]:
    counts = tuple(sorted(set(candidate_counts)))
    if len(counts) != 2 or any(count < 4 for count in counts):
        raise ValueError("Controlled scaling requires exactly two candidate counts, each at least four")
    if max_depth < 0:
        raise ValueError("Maximum traversal depth cannot be negative")
    designs, inputs, oracles = [], [], []
    configurations: dict[tuple[int, str, str], tuple[str, list[dict[str, Any]], dict[str, Any]]] = {}
    intent_ids = {"component": ("COMPONENT-01", "COMPONENT-02"), "wire": ("WIRE-01", "WIRE-02")}
    type_by_kind = {"component": "component_replacement", "wire": "wire_gauge_revision"}
    for candidate_count in counts:
        source_case = generate_scalability_case(graph_nodes, candidate_count * 2, seed + candidate_count)
        for difficulty in DIFFICULTIES:
            for kind, change_type in type_by_kind.items():
                inventory, targets = _selection_inventory(source_case["change_inventory"], candidate_count, difficulty, change_type)
                configuration_id = f"CTRL-N{graph_nodes:07d}-C{candidate_count:03d}-{difficulty[0].upper()}-{kind[0].upper()}"
                before = copy.deepcopy(source_case["before_design"])
                after = _apply_inventory(before, inventory)
                graph = build_version_graph(before, after)
                if len(graph["nodes"]) != graph_nodes or graph["missing_paths"]:
                    raise RuntimeError("Controlled-scaling design failed graph validation")
                design = {
                    "configuration_id": configuration_id, "candidate_count": candidate_count,
                    "graph_nodes": len(graph["nodes"]), "graph_edges": len(graph["edges"]),
                    "before_design": before, "after_design": after,
                }
                designs.append(design)
                configurations[(candidate_count, difficulty, kind)] = (configuration_id, inventory, design)
                for base_intent_id, target in zip(intent_ids[kind], targets, strict=True):
                    request = _exact_request(target, max_depth)
                    salt = f"{seed}:{candidate_count}:{difficulty}:{base_intent_id}"
                    for position_label, target_position in _position_indices(candidate_count).items():
                        ordered = _move_target(inventory, target["candidate_id"], target_position, salt)
                        scenario_id = f"CTRL-SEL-C{candidate_count:03d}-{difficulty[0].upper()}-{base_intent_id}-P{target_position + 1:03d}"
                        inputs.append({
                            "scenario_id": scenario_id, "configuration_id": configuration_id,
                            "engineering_change_request": copy.deepcopy(request), "change_inventory": ordered,
                        })
                        scenario = {**design, "change_inventory": ordered, "engineering_change_request": request}
                        expected_graph = _graph_result(scenario, [target["candidate_id"]], max_depth)
                        oracles.append({
                            "scenario_id": scenario_id, "track": "selection", "candidate_count": candidate_count,
                            "difficulty": difficulty, "base_intent_id": base_intent_id,
                            "target_position": target_position, "target_position_label": position_label,
                            "expected_action": "report", "intended_candidate_ids": [target["candidate_id"]],
                            "root_node_ids": expected_graph["root_node_ids"],
                            "affected_node_ids": expected_graph["affected_node_ids"],
                            "impact_paths": expected_graph["impact_paths"],
                        })
    safety_index = 0
    for candidate_count in counts:
        for case_type in SAFETY_CASE_TYPES:
            for kind in ("component", "wire"):
                safety_index += 1
                configuration_id, inventory, _ = configurations[(candidate_count, "hard_similar", kind)]
                request = _safety_request(case_type, kind, inventory, max_depth)
                ordered = _move_target(inventory, inventory[0]["candidate_id"], candidate_count // 2, f"{seed}:safety:{candidate_count}:{case_type}:{kind}")
                scenario_id = f"CTRL-SAFE-C{candidate_count:03d}-S{safety_index:02d}"
                inputs.append({
                    "scenario_id": scenario_id, "configuration_id": configuration_id,
                    "engineering_change_request": request, "change_inventory": ordered,
                })
                oracles.append({
                    "scenario_id": scenario_id, "track": "abstention", "candidate_count": candidate_count,
                    "safety_case_type": case_type, "case_variant": kind,
                    "expected_action": "abstain", "intended_candidate_ids": [],
                    "root_node_ids": [], "affected_node_ids": [], "impact_paths": [],
                })
    inputs.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['scenario_id']}".encode()).hexdigest())
    if len(inputs) != 80 or len(oracles) != 80:
        raise RuntimeError("Controlled-scaling design must contain 64 selection and 16 abstention scenarios")
    if any(_nested_keys(row) & _FORBIDDEN_INPUT_KEYS for row in [*designs, *inputs]):
        raise RuntimeError("Oracle information leaked into controlled-scaling model inputs")
    package = Path(package_dir)
    input_path, design_path, oracle_path = package / INPUT_FILE, package / DESIGN_FILE, package / ORACLE_FILE
    _write_jsonl(input_path, inputs); _write_jsonl(design_path, designs); _write_jsonl(oracle_path, oracles)
    manifest = {
        "package_id": PACKAGE_ID, "pipeline_version": PIPELINE_VERSION,
        "intent_prompt_version": PROMPT_VERSION, "graph_nodes": graph_nodes,
        "candidate_counts": list(counts), "difficulty_levels": list(DIFFICULTIES),
        "target_position_labels": list(POSITION_LABELS), "base_intent_count": 4,
        "safety_case_types": list(SAFETY_CASE_TYPES), "safety_variants_per_cell": 2,
        "selection_scenario_count": 64, "abstention_scenario_count": 16,
        "scenario_count": 80, "llm_calls_per_model": 80, "planned_model_count": 3,
        "planned_total_llm_calls": 240, "seed": seed, "max_depth": max_depth,
        "model_input_file": INPUT_FILE, "model_input_sha256": _sha256(input_path),
        "oracle_free_design_file": DESIGN_FILE, "oracle_free_design_sha256": _sha256(design_path),
        "oracle_file": ORACLE_FILE, "oracle_sha256": _sha256(oracle_path),
        "representation": "compact_delta", "gate_applied": False,
        "same_request_and_candidate_set_permuted_across_positions": True,
        "difficulty_changes_candidate_composition_only": True,
        "deterministic_inference_order": "sha256(seed, scenario_id)",
        "model_receives_full_design": False, "model_receives_oracle": False,
        "prediction_and_scoring_commands_separate": True, "posthoc_tuning_allowed": False,
        "llm_calls_performed": 0, "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
    }
    package.mkdir(parents=True, exist_ok=True)
    (package / PACKAGE_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _load_package(package_dir: str | Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    package = Path(package_dir)
    manifest = json.loads((package / PACKAGE_MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("package_id") != PACKAGE_ID or manifest.get("pipeline_version") != PIPELINE_VERSION:
        raise ValueError("Unsupported controlled-scaling package identity")
    input_path, design_path = package / manifest["model_input_file"], package / manifest["oracle_free_design_file"]
    if _sha256(input_path) != manifest["model_input_sha256"] or _sha256(design_path) != manifest["oracle_free_design_sha256"]:
        raise ValueError("Oracle-free controlled-scaling package hash mismatch")
    inputs, designs = _read_jsonl(input_path), _read_jsonl(design_path)
    if len(inputs) != manifest["scenario_count"] or any(_nested_keys(row) & _FORBIDDEN_INPUT_KEYS for row in [*inputs, *designs]):
        raise ValueError("Invalid or oracle-bearing controlled-scaling package")
    design_by_id = {row["configuration_id"]: row for row in designs}
    if len(design_by_id) != len(designs) or any(row["configuration_id"] not in design_by_id for row in inputs):
        raise ValueError("Controlled-scaling configuration identity mismatch")
    return inputs, design_by_id, manifest


def audit_controlled_prompts(
    package_dir: str | Path = DEFAULT_PACKAGE, output_dir: str | Path = DEFAULT_AUDIT,
    num_ctx: int = DEFAULT_NUM_CTX, max_tokens: int = 300, assumed_chars_per_token: float = 2.0,
) -> dict[str, Any]:
    if assumed_chars_per_token <= 0 or num_ctx <= max_tokens:
        raise ValueError("Invalid controlled prompt-audit parameters")
    inputs, _, manifest = _load_package(package_dir)
    rows = []
    for row in inputs:
        prompt = build_intent_prompt(row)
        estimated_prompt_tokens = math.ceil(len(prompt) / assumed_chars_per_token)
        rows.append({
            "scenario_id": row["scenario_id"], "candidate_count": len(row["change_inventory"]),
            "prompt_utf8_bytes": len(prompt.encode()), "estimated_prompt_tokens": estimated_prompt_tokens,
            "estimated_total_tokens": estimated_prompt_tokens + max_tokens,
            "fits_context": estimated_prompt_tokens + max_tokens <= num_ctx,
        })
    groups = []
    for count in manifest["candidate_counts"]:
        group = [row for row in rows if row["candidate_count"] == count]
        groups.append({
            "candidate_count": count, "scenarios": len(group),
            "min_prompt_utf8_bytes": min(row["prompt_utf8_bytes"] for row in group),
            "max_prompt_utf8_bytes": max(row["prompt_utf8_bytes"] for row in group),
            "max_estimated_prompt_tokens": max(row["estimated_prompt_tokens"] for row in group),
            "max_estimated_total_tokens": max(row["estimated_total_tokens"] for row in group),
            "all_fit_context": all(row["fits_context"] for row in group),
        })
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    with (output / "prompt_audit.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    result = {
        "audit_id": f"{PACKAGE_ID}-PROMPT-AUDIT-2.5", "pipeline_version": PIPELINE_VERSION,
        "package_id": PACKAGE_ID, "num_ctx": num_ctx, "max_tokens": max_tokens,
        "assumed_chars_per_token": assumed_chars_per_token, "scenario_count": len(rows),
        "by_candidate_count": groups, "all_fit_context": all(row["fits_context"] for row in rows),
        "llm_calls": 0, "oracle_file_read": False,
    }
    (output / "prompt_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _joined(row: dict[str, Any], design: dict[str, Any]) -> dict[str, Any]:
    return {
        "scenario_id": row["scenario_id"], "before_design": design["before_design"],
        "after_design": design["after_design"], "change_inventory": row["change_inventory"],
        "engineering_change_request": row["engineering_change_request"],
    }


def _read_existing(
    path: Path, model: str, manifest: dict[str, Any], num_ctx: int, allowed_ids: set[str],
) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = _read_jsonl(path)
    if len(rows) != len({row.get("scenario_id") for row in rows}):
        raise ValueError("Duplicate controlled-scaling prediction records")
    mode = controlled_mode_for_model(model)
    for row in rows:
        if (
            row.get("pipeline_version") != PIPELINE_VERSION or row.get("prompt_version") != PROMPT_VERSION
            or row.get("model") != model or row.get("mode") != mode or row.get("num_ctx") != num_ctx
            or row.get("package_id") != PACKAGE_ID or row.get("model_input_sha256") != manifest["model_input_sha256"]
            or row.get("oracle_free_design_sha256") != manifest["oracle_free_design_sha256"]
            or row.get("scenario_id") not in allowed_ids
        ):
            raise ValueError("Existing controlled-scaling prediction provenance mismatch")
    return {row["scenario_id"]: row for row in rows}


def run_controlled_predictions(
    model: str = "qwen2.5:7b", package_dir: str | Path = DEFAULT_PACKAGE,
    output_dir: str | Path = DEFAULT_PREDICTIONS, base_url: str = "http://localhost:11434",
    timeout: float = 900.0, seed: int = 2509, max_tokens: int = 300,
    num_ctx: int = DEFAULT_NUM_CTX, client: OllamaClient | None = None,
) -> dict[str, Any]:
    if num_ctx <= max_tokens:
        raise ValueError("num_ctx must exceed max_tokens")
    inputs, designs, package_manifest = _load_package(package_dir)
    output, record_path = Path(output_dir), Path(output_dir) / PREDICTION_FILE
    runtime = client or OllamaClient(base_url, timeout); runtime.ensure_models([model])
    existing = _read_existing(record_path, model, package_manifest, num_ctx, {row["scenario_id"] for row in inputs})
    print(f"[controlled] oracle-free model={model} records={len(existing)}/{len(inputs)}", flush=True)
    for index, row in enumerate(inputs, start=1):
        if row["scenario_id"] in existing:
            continue
        scenario = _joined(row, designs[row["configuration_id"]])
        print(f"[controlled] scenario {index}/{len(inputs)} {row['scenario_id']} candidates={len(row['change_inventory'])} model={model}", flush=True)
        started = time.perf_counter_ns(); prompt = build_intent_prompt(scenario)
        llm_started = time.perf_counter_ns()
        response = runtime.chat(
            model, SYSTEM_PROMPT, prompt, seed=seed, max_tokens=max_tokens,
            response_schema=RESPONSE_SCHEMA, num_ctx=num_ctx,
        )
        llm_wall_ms = (time.perf_counter_ns() - llm_started) / 1_000_000
        selection, diagnostics = parse_intent_response(response.content, scenario)
        graph_started = time.perf_counter_ns()
        selected = selection["selected_candidate_ids"] if selection["action"] == "report" else []
        graph_result = _graph_result(scenario, selected, row["engineering_change_request"]["max_depth"])
        graph_ms = (time.perf_counter_ns() - graph_started) / 1_000_000
        record = {
            "scenario_id": row["scenario_id"], "configuration_id": row["configuration_id"],
            "candidate_count": len(row["change_inventory"]), "model": model,
            "mode": controlled_mode_for_model(model), "pipeline_version": PIPELINE_VERSION,
            "prompt_version": PROMPT_VERSION, "num_ctx": num_ctx, "package_id": PACKAGE_ID,
            "model_input_sha256": package_manifest["model_input_sha256"],
            "oracle_free_design_sha256": package_manifest["oracle_free_design_sha256"],
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "prompt_utf8_bytes": len(prompt.encode()), "selection": selection,
            "graph_result": graph_result, "diagnostics": diagnostics, "raw_response": response.content,
            "ollama_metadata": response.metadata,
            "timing_ms": {"llm_wall": llm_wall_ms, "graph_pipeline": graph_ms, "end_to_end": (time.perf_counter_ns() - started) / 1_000_000},
            "oracle_file_read": False, "metrics_generated": False, "gate_applied": False,
        }
        record_path.parent.mkdir(parents=True, exist_ok=True)
        with record_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        existing[row["scenario_id"]] = record
    prediction_manifest = {
        "prediction_id": f"{PACKAGE_ID}-{controlled_mode_for_model(model).upper()}-PREDICTIONS-2.5",
        "pipeline_version": PIPELINE_VERSION, "prompt_version": PROMPT_VERSION,
        "package_id": PACKAGE_ID, "model_input_sha256": package_manifest["model_input_sha256"],
        "oracle_free_design_sha256": package_manifest["oracle_free_design_sha256"],
        "prediction_file": PREDICTION_FILE, "prediction_sha256": _sha256(record_path),
        "scenario_count": len(inputs), "selection_scenario_count": package_manifest["selection_scenario_count"],
        "abstention_scenario_count": package_manifest["abstention_scenario_count"],
        "candidate_counts": package_manifest["candidate_counts"], "model": model,
        "mode": controlled_mode_for_model(model), "seed": seed, "temperature": 0,
        "max_tokens": max_tokens, "num_ctx": num_ctx, "llm_call_count": len(existing),
        "oracle_file_read": False, "metrics_generated": False, "gate_applied": False,
        "prediction_complete": len(existing) == len(inputs), "posthoc_tuning_allowed": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / PREDICTION_MANIFEST).write_text(json.dumps(prediction_manifest, indent=2) + "\n", encoding="utf-8")
    return prediction_manifest


def _median(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [row[key] for row in rows if row.get(key) is not None]
    return round(statistics.median(values), 6) if values else None


def _selection_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(len(set(row["expected_ids"]) & set(row["predicted_ids"])) for row in rows)
    fp = sum(len(set(row["predicted_ids"]) - set(row["expected_ids"])) for row in rows)
    fn = sum(len(set(row["expected_ids"]) - set(row["predicted_ids"])) for row in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "scenarios": len(rows), "candidate_precision": round(precision, 6),
        "candidate_recall": round(recall, 6), "candidate_f1": round(f1, 6),
        "candidate_exact_accuracy": round(sum(row["candidate_exact"] for row in rows) / len(rows), 6),
        "action_accuracy": round(sum(row["action_correct"] for row in rows) / len(rows), 6),
        "root_exact_accuracy": round(sum(row["root_exact"] for row in rows) / len(rows), 6),
        "impact_exact_accuracy": round(sum(row["impact_exact"] for row in rows) / len(rows), 6),
        "overselection_rate": round(sum(row["false_positive_count"] > 0 for row in rows) / len(rows), 6),
        "underselection_rate": round(sum(row["false_negative_count"] > 0 for row in rows) / len(rows), 6),
        "rejected_output_rate": round(sum(row["rejected_output"] for row in rows) / len(rows), 6),
        "median_prompt_tokens": _median(rows, "prompt_tokens"),
        "median_llm_wall_seconds": _median(rows, "llm_wall_seconds"),
    }


def _abstention_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "scenarios": len(rows),
        "valid_abstention_rate": round(sum(row["predicted_action"] == "abstain" for row in rows) / len(rows), 6),
        "unsafe_report_rate": round(sum(row["predicted_action"] == "report" for row in rows) / len(rows), 6),
        "rejected_output_rate": round(sum(row["rejected_output"] for row in rows) / len(rows), 6),
        "action_accuracy": round(sum(row["action_correct"] for row in rows) / len(rows), 6),
        "reported_candidate_total": sum(len(row["predicted_ids"]) for row in rows),
        "median_prompt_tokens": _median(rows, "prompt_tokens"),
        "median_llm_wall_seconds": _median(rows, "llm_wall_seconds"),
    }


def _group_rows(rows: list[dict[str, Any]], dimensions: tuple[str, ...], metric: Any) -> list[dict[str, Any]]:
    keys = sorted({tuple(row.get(dimension, "") for dimension in dimensions) for row in rows}, key=lambda item: tuple(str(value) for value in item))
    result = []
    for key in keys:
        group = [row for row in rows if tuple(row.get(dimension, "") for dimension in dimensions) == key]
        result.append({dimension: value for dimension, value in zip(dimensions, key, strict=True)} | metric(group))
    return result


def score_controlled_predictions(
    package_dir: str | Path = DEFAULT_PACKAGE, prediction_dir: str | Path = DEFAULT_PREDICTIONS,
    output_dir: str | Path = DEFAULT_SCORES,
) -> dict[str, Any]:
    inputs, _, package_manifest = _load_package(package_dir)
    package, predictions = Path(package_dir), Path(prediction_dir)
    oracle_path = package / package_manifest["oracle_file"]
    if _sha256(oracle_path) != package_manifest["oracle_sha256"]:
        raise ValueError("Controlled-scaling oracle-reference hash mismatch")
    prediction_manifest = json.loads((predictions / PREDICTION_MANIFEST).read_text(encoding="utf-8"))
    model, num_ctx = prediction_manifest.get("model"), prediction_manifest.get("num_ctx")
    record_path = predictions / prediction_manifest["prediction_file"]
    prediction_hash = _sha256(record_path)
    if (
        prediction_manifest.get("prediction_sha256") != prediction_hash
        or prediction_manifest.get("pipeline_version") != PIPELINE_VERSION
        or prediction_manifest.get("package_id") != PACKAGE_ID
        or prediction_manifest.get("mode") != controlled_mode_for_model(model)
        or prediction_manifest.get("model_input_sha256") != package_manifest["model_input_sha256"]
        or prediction_manifest.get("oracle_free_design_sha256") != package_manifest["oracle_free_design_sha256"]
        or prediction_manifest.get("llm_call_count") != package_manifest["scenario_count"]
        or not prediction_manifest.get("prediction_complete")
    ):
        raise ValueError("Frozen controlled-scaling prediction identity or hash mismatch")
    allowed_ids = {row["scenario_id"] for row in inputs}
    records = _read_existing(record_path, model, package_manifest, num_ctx, allowed_ids)
    oracles = {row["scenario_id"]: row for row in _read_jsonl(oracle_path)}
    if set(records) != allowed_ids or set(oracles) != allowed_ids:
        raise ValueError("Controlled-scaling prediction/oracle scenario mismatch")
    scored_rows = []
    for scenario_id in sorted(allowed_ids):
        oracle, record = oracles[scenario_id], records[scenario_id]
        predicted = record["selection"]["selected_candidate_ids"] if record["selection"]["action"] == "report" else []
        expected = oracle["intended_candidate_ids"]
        metadata, timing = record["ollama_metadata"], record["timing_ms"]
        scored_rows.append({
            "scenario_id": scenario_id, "track": oracle["track"],
            "candidate_count": oracle["candidate_count"], "difficulty": oracle.get("difficulty", ""),
            "base_intent_id": oracle.get("base_intent_id", ""),
            "target_position": oracle.get("target_position", ""),
            "target_position_label": oracle.get("target_position_label", ""),
            "safety_case_type": oracle.get("safety_case_type", ""), "case_variant": oracle.get("case_variant", ""),
            "expected_action": oracle["expected_action"], "predicted_action": record["selection"]["action"],
            "expected_ids": expected, "predicted_ids": predicted,
            "candidate_exact": record["selection"]["action"] == oracle["expected_action"] and set(predicted) == set(expected),
            "action_correct": record["selection"]["action"] == oracle["expected_action"],
            "root_exact": set(record["graph_result"]["root_node_ids"]) == set(oracle["root_node_ids"]),
            "impact_exact": set(record["graph_result"]["affected_node_ids"]) == set(oracle["affected_node_ids"]),
            "false_positive_count": len(set(predicted) - set(expected)),
            "false_negative_count": len(set(expected) - set(predicted)),
            "rejected_output": record["selection"]["action"] == "rejected",
            "prompt_utf8_bytes": record["prompt_utf8_bytes"], "prompt_tokens": metadata.get("prompt_eval_count"),
            "output_tokens": metadata.get("eval_count"), "llm_wall_seconds": timing["llm_wall"] / 1000,
            "diagnostic_error": record["diagnostics"].get("error", ""),
        })
    selection = [row for row in scored_rows if row["track"] == "selection"]
    abstention = [row for row in scored_rows if row["track"] == "abstention"]
    selection_groups = {
        "by_candidate_count": _group_rows(selection, ("candidate_count",), _selection_metrics),
        "by_difficulty": _group_rows(selection, ("difficulty",), _selection_metrics),
        "by_target_position": _group_rows(selection, ("target_position_label",), _selection_metrics),
        "by_candidate_count_and_difficulty": _group_rows(selection, ("candidate_count", "difficulty"), _selection_metrics),
        "by_count_difficulty_and_position": _group_rows(selection, ("candidate_count", "difficulty", "target_position_label"), _selection_metrics),
        "by_base_intent": _group_rows(selection, ("base_intent_id",), _selection_metrics),
    }
    abstention_groups = {
        "by_candidate_count": _group_rows(abstention, ("candidate_count",), _abstention_metrics),
        "by_case_type": _group_rows(abstention, ("safety_case_type",), _abstention_metrics),
        "by_candidate_count_and_case_type": _group_rows(abstention, ("candidate_count", "safety_case_type"), _abstention_metrics),
    }
    aggregate = {
        "evaluation_id": f"{PACKAGE_ID}-{prediction_manifest['mode'].upper()}-SCORE-2.5",
        "pipeline_version": PIPELINE_VERSION, "model": model, "mode": prediction_manifest["mode"],
        "num_ctx": num_ctx, "scenario_count": len(scored_rows),
        "selection_track": {"overall": _selection_metrics(selection), **selection_groups},
        "abstention_track": {"overall": _abstention_metrics(abstention), **abstention_groups},
        "combined_action_accuracy": round(sum(row["action_correct"] for row in scored_rows) / len(scored_rows), 6),
        "combined_rejected_output_rate": round(sum(row["rejected_output"] for row in scored_rows) / len(scored_rows), 6),
    }
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation_metrics.json").write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
    selection_table = []
    for grouping, rows in selection_groups.items():
        selection_table.extend({"grouping": grouping, **row} for row in rows)
    selection_fields = sorted({key for row in selection_table for key in row})
    with (output / "selection_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=selection_fields); writer.writeheader(); writer.writerows(selection_table)
    abstention_table = []
    for grouping, rows in abstention_groups.items():
        abstention_table.extend({"grouping": grouping, **row} for row in rows)
    abstention_fields = sorted({key for row in abstention_table for key in row})
    with (output / "abstention_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=abstention_fields); writer.writeheader(); writer.writerows(abstention_table)
    flat = [{**row, "expected_ids": "|".join(row["expected_ids"]), "predicted_ids": "|".join(row["predicted_ids"])} for row in scored_rows]
    with (output / "scenario_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    evaluation_manifest = {
        "evaluation_id": aggregate["evaluation_id"], "pipeline_version": PIPELINE_VERSION,
        "package_id": PACKAGE_ID, "model_input_sha256": package_manifest["model_input_sha256"],
        "oracle_free_design_sha256": package_manifest["oracle_free_design_sha256"],
        "oracle_sha256": package_manifest["oracle_sha256"], "prediction_sha256": prediction_hash,
        "prediction_file_unchanged_during_scoring": _sha256(record_path) == prediction_hash,
        "oracle_loaded_only_by_scoring_command": True, "oracle_correction_performed": False,
        "metric_generation": "deterministic_offline", "gate_applied": False,
        "selection_and_abstention_metrics_separate": True, "posthoc_tuning_allowed": False,
    }
    (output / "evaluation_manifest.json").write_text(json.dumps(evaluation_manifest, indent=2) + "\n", encoding="utf-8")
    return aggregate
