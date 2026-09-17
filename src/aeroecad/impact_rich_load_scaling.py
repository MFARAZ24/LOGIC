from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from .impact_intent_llm import PIPELINE_VERSION as PROMPT_VERSION
from .impact_intent_llm import RESPONSE_SCHEMA, SYSTEM_PROMPT, build_intent_prompt, parse_intent_response
from .impact_intent_protocol import intent_mode_for_model
from .impact_load_scaling import (
    _graph_result,
    _group_metrics,
    _nested_keys,
    _ordered_inventory,
    _read_jsonl,
    _sha256,
    _target_positions,
    _write_jsonl,
)
from .impact_scalability import generate_scalability_case
from .ollama import OllamaClient

DEFAULT_PACKAGE = Path("benchmark/v24/intent_rich_candidate_load")
DEFAULT_PREDICTIONS = Path("results/impact_v24_rich_candidate_load_predictions")
DEFAULT_SCORES = Path("results/impact_v24_rich_candidate_load_scored")
DEFAULT_AUDIT = Path("results/impact_v24_rich_prompt_audit")
DEFAULT_CANDIDATE_COUNTS = (4, 16, 64)
DEFAULT_NUM_CTX = 32_768
REPRESENTATIONS = ("compact_delta", "rich_local_graph_delta")
PACKAGE_ID = "AEROELECBENCH-IMPACT-INTENT-RICH-CANDIDATE-LOAD-1.0"
PIPELINE_VERSION = "2.4.0"
INPUT_FILES = {representation: f"{representation}_inputs.jsonl" for representation in REPRESENTATIONS}
DESIGN_FILE = "oracle_free_designs.jsonl"
ORACLE_FILE = "oracle_reference.jsonl"
PACKAGE_MANIFEST = "package_manifest.json"
PREDICTION_FILE = "rich_load_predictions.jsonl"
PREDICTION_MANIFEST = "prediction_manifest.json"
_FORBIDDEN_INPUT_KEYS = frozenset({
    "expected_action", "intended_candidate_ids", "intent_oracle", "impact_oracle",
    "root_node_ids", "affected_node_ids", "impact_paths", "target_candidate_id",
    "target_position", "source_scenario_id",
})
_TYPE_LABELS = {
    "flight_display": ("primary flight display", "flight deck display", "avionics"),
    "data_concentrator": ("aircraft data concentrator", "data hub", "avionics data"),
    "power_controller": ("electrical power controller", "power control unit", "electrical power"),
    "navigation_unit": ("navigation processing unit", "navigation computer", "navigation"),
}


def rich_load_mode_for_model(model: str, representation: str) -> str:
    if representation not in REPRESENTATIONS:
        raise ValueError(f"representation must be one of {', '.join(REPRESENTATIONS)}")
    prefix = intent_mode_for_model(model).removesuffix("_intent_graph")
    return f"{prefix}_{representation}_candidate_load"


def _component_context(component: dict[str, Any]) -> dict[str, Any]:
    index = int(component["id"].rsplit("-", 1)[1])
    functional_name, alias_prefix, subsystem = _TYPE_LABELS[component["type"]]
    return {
        "component_id": component["id"],
        "component_type": component["type"],
        "functional_name": f"{functional_name} {index:06d}",
        "alias": f"{alias_prefix} {index:06d}",
        "subsystem": subsystem,
        "zone": component["zone"],
    }


def _wire_context(wire: dict[str, Any], before: dict[str, Any]) -> dict[str, Any]:
    wire_index = int(wire["id"].rsplit("-", 1)[1])
    component_by_id = {component["id"]: component for component in before["components"]}
    source = _component_context(component_by_id[wire["source"]["component_id"]])
    target = _component_context(component_by_id[wire["target"]["component_id"]])
    return {
        "wire_id": wire["id"],
        "functional_name": f"{target['functional_name']} power feeder",
        "alias": f"feeder {wire_index:07d}",
        "harness_id": f"HARNESS-SCALE-{wire_index // 32:04d}",
        "net_id": f"NET-SCALE-{wire_index:07d}",
        "requirement_ids": wire["requirement_ids"],
        "source_endpoint": {**source, "pin_id": wire["source"]["pin_id"]},
        "target_endpoint": {**target, "pin_id": wire["target"]["pin_id"]},
    }


def _enrich_candidate(candidate: dict[str, Any], before: dict[str, Any]) -> dict[str, Any]:
    enriched = copy.deepcopy(candidate)
    operation = candidate["operations"][0]
    if candidate["change_type"] == "component_replacement":
        index = int(operation["path"].split("[")[1].split("]")[0])
        component = before["components"][index]
        entity = _component_context(component)
        connected = []
        for wire in before["wires"]:
            for endpoint_name in ("source", "target"):
                endpoint = wire[endpoint_name]
                if endpoint["component_id"] == component["id"]:
                    peer_name = "target" if endpoint_name == "source" else "source"
                    peer_id = wire[peer_name]["component_id"]
                    peer = next(item for item in before["components"] if item["id"] == peer_id)
                    peer_context = _component_context(peer)
                    connected.append({
                        "wire_id": wire["id"], "local_pin_id": endpoint["pin_id"],
                        "peer_component_id": peer_context["component_id"],
                        "peer_functional_name": peer_context["functional_name"],
                    })
                    break
            if connected:
                break
        enriched["semantic_context"] = {
            "entity": entity,
            "changed_values": {"field": "part_number", "before": operation["before"], "after": operation["after"]},
            "endpoints": connected,
            "local_relations": [{
                "source": entity["component_id"], "relation": "connected_via",
                "target": connected[0]["wire_id"],
            }] if connected else [],
        }
    else:
        index = int(operation["path"].split("[")[1].split("]")[0])
        wire = before["wires"][index]
        context = _wire_context(wire, before)
        enriched["semantic_context"] = {
            "entity": {key: value for key, value in context.items() if not key.endswith("_endpoint")},
            "changed_values": {"field": "gauge_awg", "before": operation["before"], "after": operation["after"]},
            "endpoints": [
                {
                    "component_id": endpoint["component_id"],
                    "functional_name": endpoint["functional_name"],
                    "pin_id": endpoint["pin_id"],
                }
                for endpoint in (context["source_endpoint"], context["target_endpoint"])
            ],
            "local_relations": [{
                "source": context["source_endpoint"]["component_id"],
                "relation": "feeds_via", "target": context["target_endpoint"]["component_id"],
            }],
        }
    return enriched


def _semantic_request(candidate: dict[str, Any], before: dict[str, Any]) -> str:
    rich = _enrich_candidate(candidate, before)["semantic_context"]
    change = rich["changed_values"]
    entity = rich["entity"]
    if candidate["change_type"] == "component_replacement":
        return (
            f"Assess only replacement of {entity['alias']} ({entity['functional_name']}) in the "
            f"{entity['subsystem']} subsystem from part {change['before']} to {change['after']}. "
            "Every other observed edit is outside authorized scope."
        )
    return (
        f"Assess only the conductor-gauge revision for {entity['alias']} on harness "
        f"{entity['harness_id']} and net {entity['net_id']} from {change['before']} AWG to "
        f"{change['after']} AWG. Every other observed edit is outside authorized scope."
    )


def prepare_rich_load_scaling_package(
    package_dir: str | Path = DEFAULT_PACKAGE,
    graph_nodes: int = 10_000,
    candidate_counts: tuple[int, ...] = DEFAULT_CANDIDATE_COUNTS,
    trials_per_count: int = 4,
    seed: int = 2409,
    max_depth: int = 3,
) -> dict[str, Any]:
    counts = tuple(sorted(set(candidate_counts)))
    if not counts or any(count < trials_per_count for count in counts):
        raise ValueError("Every candidate count must support the requested number of trials")
    designs: list[dict[str, Any]] = []
    inputs = {representation: [] for representation in REPRESENTATIONS}
    oracles: list[dict[str, Any]] = []
    for candidate_count in counts:
        case = generate_scalability_case(graph_nodes, candidate_count, seed)
        configuration_id = f"RICH-LOAD-N{graph_nodes:07d}-C{candidate_count:03d}"
        designs.append({
            "configuration_id": configuration_id,
            "before_design": case["before_design"],
            "after_design": case["after_design"],
        })
        positions = _target_positions(candidate_count, trials_per_count)
        for trial_index, target_position in enumerate(positions, start=1):
            target = case["change_inventory"][trial_index - 1]
            ordered = _ordered_inventory(
                case["change_inventory"], target["candidate_id"], target_position,
                seed + candidate_count + trial_index,
            )
            scenario_id = f"RICH-LOAD-C{candidate_count:03d}-T{trial_index:02d}"
            request = {"text": _semantic_request(target, case["before_design"]), "max_depth": max_depth}
            base = {
                "scenario_id": scenario_id,
                "configuration_id": configuration_id,
                "engineering_change_request": request,
            }
            inputs["compact_delta"].append({**base, "change_inventory": copy.deepcopy(ordered)})
            rich_inventory = [_enrich_candidate(item, case["before_design"]) for item in ordered]
            inputs["rich_local_graph_delta"].append({**base, "change_inventory": rich_inventory})
            joined = {**case, "change_inventory": ordered, "engineering_change_request": request}
            expected_graph = _graph_result(joined, [target["candidate_id"]], max_depth)
            oracles.append({
                "scenario_id": scenario_id,
                "candidate_count": candidate_count,
                "target_position": target_position,
                "expected_action": "report",
                "intended_candidate_ids": [target["candidate_id"]],
                "root_node_ids": expected_graph["root_node_ids"],
                "affected_node_ids": expected_graph["affected_node_ids"],
                "impact_paths": expected_graph["impact_paths"],
            })
    count_rank = {count: index for index, count in enumerate(counts)}
    order_key = lambda row: (
        int(row["scenario_id"].rsplit("T", 1)[1]),
        (count_rank[len(row["change_inventory"])] - (int(row["scenario_id"].rsplit("T", 1)[1]) - 1)) % len(counts),
    )
    for representation in REPRESENTATIONS:
        inputs[representation].sort(key=order_key)
    if any(_nested_keys(row) & _FORBIDDEN_INPUT_KEYS for rows in inputs.values() for row in rows):
        raise RuntimeError("Oracle information leaked into rich-load model inputs")
    compact_rows, rich_rows = inputs["compact_delta"], inputs["rich_local_graph_delta"]
    for compact, rich in zip(compact_rows, rich_rows, strict=True):
        compact_ids = [item["candidate_id"] for item in compact["change_inventory"]]
        rich_ids = [item["candidate_id"] for item in rich["change_inventory"]]
        if compact["scenario_id"] != rich["scenario_id"] or compact_ids != rich_ids or compact["engineering_change_request"] != rich["engineering_change_request"]:
            raise RuntimeError("Representation parity failed")
    package = Path(package_dir)
    package.mkdir(parents=True, exist_ok=True)
    design_path, oracle_path = package / DESIGN_FILE, package / ORACLE_FILE
    _write_jsonl(design_path, designs)
    _write_jsonl(oracle_path, oracles)
    input_hashes: dict[str, str] = {}
    for representation, rows in inputs.items():
        path = package / INPUT_FILES[representation]
        _write_jsonl(path, rows)
        input_hashes[representation] = _sha256(path)
    manifest = {
        "package_id": PACKAGE_ID,
        "pipeline_version": PIPELINE_VERSION,
        "intent_prompt_version": PROMPT_VERSION,
        "graph_nodes": graph_nodes,
        "candidate_counts": list(counts),
        "trials_per_candidate_count": trials_per_count,
        "scenario_count": len(oracles),
        "seed": seed,
        "max_depth": max_depth,
        "representations": list(REPRESENTATIONS),
        "input_files": INPUT_FILES,
        "input_sha256": input_hashes,
        "oracle_free_design_file": DESIGN_FILE,
        "oracle_free_design_sha256": _sha256(design_path),
        "oracle_file": ORACLE_FILE,
        "oracle_sha256": _sha256(oracle_path),
        "paired_requests_and_candidate_order": True,
        "rich_context_bounded": True,
        "model_receives_full_design": False,
        "model_receives_oracle": False,
        "prediction_and_scoring_commands_separate": True,
        "posthoc_tuning_allowed": False,
        "llm_calls_performed": 0,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
    }
    (package / PACKAGE_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _load_package(package_dir: str | Path, representation: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    if representation not in REPRESENTATIONS:
        raise ValueError(f"representation must be one of {', '.join(REPRESENTATIONS)}")
    package = Path(package_dir)
    manifest = json.loads((package / PACKAGE_MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("package_id") != PACKAGE_ID or manifest.get("pipeline_version") != PIPELINE_VERSION:
        raise ValueError("Unsupported rich-load package identity")
    input_path = package / manifest["input_files"][representation]
    design_path = package / manifest["oracle_free_design_file"]
    if _sha256(input_path) != manifest["input_sha256"][representation] or _sha256(design_path) != manifest["oracle_free_design_sha256"]:
        raise ValueError("Oracle-free rich-load package hash mismatch")
    inputs, designs = _read_jsonl(input_path), _read_jsonl(design_path)
    if len(inputs) != manifest["scenario_count"] or any(_nested_keys(row) & _FORBIDDEN_INPUT_KEYS for row in [*inputs, *designs]):
        raise ValueError("Invalid or oracle-bearing rich-load package")
    design_by_id = {row["configuration_id"]: row for row in designs}
    if len(design_by_id) != len(designs) or any(row["configuration_id"] not in design_by_id for row in inputs):
        raise ValueError("Rich-load configuration identity mismatch")
    return inputs, design_by_id, manifest


def build_rich_load_prompt(row: dict[str, Any], representation: str) -> str:
    payload = json.loads(build_intent_prompt(row))
    if representation == "rich_local_graph_delta":
        by_id = {item["candidate_id"]: item for item in row["change_inventory"]}
        for candidate in payload["candidate_inventory"]:
            candidate["semantic_context"] = by_id[candidate["candidate_id"]]["semantic_context"]
    elif representation != "compact_delta":
        raise ValueError(f"representation must be one of {', '.join(REPRESENTATIONS)}")
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


def audit_rich_load_prompts(
    package_dir: str | Path = DEFAULT_PACKAGE,
    output_dir: str | Path = DEFAULT_AUDIT,
    representation: str = "rich_local_graph_delta",
    num_ctx: int = DEFAULT_NUM_CTX,
    max_tokens: int = 300,
    assumed_chars_per_token: float = 2.0,
) -> dict[str, Any]:
    if assumed_chars_per_token <= 0 or num_ctx <= max_tokens:
        raise ValueError("Invalid context-audit parameters")
    inputs, _, package_manifest = _load_package(package_dir, representation)
    rows = []
    for row in inputs:
        prompt = build_rich_load_prompt(row, representation)
        estimated_prompt_tokens = math.ceil(len(prompt) / assumed_chars_per_token)
        estimated_total_tokens = estimated_prompt_tokens + max_tokens
        rows.append({
            "scenario_id": row["scenario_id"],
            "candidate_count": len(row["change_inventory"]),
            "prompt_utf8_bytes": len(prompt.encode()),
            "estimated_prompt_tokens": estimated_prompt_tokens,
            "estimated_total_tokens": estimated_total_tokens,
            "context_utilization": round(estimated_total_tokens / num_ctx, 6),
            "fits_context": estimated_total_tokens <= num_ctx,
        })
    summaries = []
    for count in package_manifest["candidate_counts"]:
        group = [row for row in rows if row["candidate_count"] == count]
        summaries.append({
            "candidate_count": count,
            "scenarios": len(group),
            "min_prompt_utf8_bytes": min(row["prompt_utf8_bytes"] for row in group),
            "max_prompt_utf8_bytes": max(row["prompt_utf8_bytes"] for row in group),
            "max_estimated_prompt_tokens": max(row["estimated_prompt_tokens"] for row in group),
            "max_estimated_total_tokens": max(row["estimated_total_tokens"] for row in group),
            "max_context_utilization": max(row["context_utilization"] for row in group),
            "all_fit_context": all(row["fits_context"] for row in group),
        })
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "prompt_audit.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "audit_id": f"{PACKAGE_ID}-{representation.upper()}-PROMPT-AUDIT-2.4",
        "pipeline_version": PIPELINE_VERSION,
        "package_id": PACKAGE_ID,
        "representation": representation,
        "num_ctx": num_ctx,
        "max_tokens": max_tokens,
        "assumed_chars_per_token": assumed_chars_per_token,
        "scenario_count": len(rows),
        "by_candidate_count": summaries,
        "all_fit_context": all(row["fits_context"] for row in rows),
        "llm_calls": 0,
        "oracle_file_read": False,
    }
    (output / "prompt_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _joined(row: dict[str, Any], design: dict[str, Any]) -> dict[str, Any]:
    return {
        "scenario_id": row["scenario_id"],
        "before_design": design["before_design"],
        "after_design": design["after_design"],
        "change_inventory": row["change_inventory"],
        "engineering_change_request": row["engineering_change_request"],
    }


def _read_existing(
    path: Path, model: str, representation: str, manifest: dict[str, Any], num_ctx: int,
    allowed_ids: set[str],
) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = _read_jsonl(path)
    if len(rows) != len({row.get("scenario_id") for row in rows}):
        raise ValueError("Duplicate rich-load prediction records")
    mode = rich_load_mode_for_model(model, representation)
    for row in rows:
        if (
            row.get("pipeline_version") != PIPELINE_VERSION
            or row.get("prompt_version") != PROMPT_VERSION
            or row.get("model") != model
            or row.get("mode") != mode
            or row.get("representation") != representation
            or row.get("num_ctx") != num_ctx
            or row.get("input_sha256") != manifest["input_sha256"][representation]
            or row.get("oracle_free_design_sha256") != manifest["oracle_free_design_sha256"]
            or row.get("scenario_id") not in allowed_ids
        ):
            raise ValueError("Existing rich-load prediction provenance mismatch")
    return {row["scenario_id"]: row for row in rows}


def run_rich_load_predictions(
    model: str = "qwen2.5:7b",
    representation: str = "rich_local_graph_delta",
    package_dir: str | Path = DEFAULT_PACKAGE,
    output_dir: str | Path = DEFAULT_PREDICTIONS,
    base_url: str = "http://localhost:11434",
    timeout: float = 900.0,
    seed: int = 2409,
    max_tokens: int = 300,
    num_ctx: int = DEFAULT_NUM_CTX,
    client: OllamaClient | None = None,
) -> dict[str, Any]:
    inputs, designs, package_manifest = _load_package(package_dir, representation)
    output = Path(output_dir)
    record_path = output / PREDICTION_FILE
    runtime = client or OllamaClient(base_url, timeout)
    runtime.ensure_models([model])
    existing = _read_existing(
        record_path, model, representation, package_manifest, num_ctx,
        {row["scenario_id"] for row in inputs},
    )
    completed = len(existing)
    for index, row in enumerate(inputs, start=1):
        if row["scenario_id"] in existing:
            continue
        scenario = _joined(row, designs[row["configuration_id"]])
        print(
            f"[rich-load] {representation} scenario {index}/{len(inputs)} "
            f"{row['scenario_id']} candidates={len(row['change_inventory'])} model={model}",
            flush=True,
        )
        started = time.perf_counter_ns()
        prompt = build_rich_load_prompt(row, representation)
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
            "scenario_id": row["scenario_id"],
            "configuration_id": row["configuration_id"],
            "candidate_count": len(row["change_inventory"]),
            "model": model,
            "mode": rich_load_mode_for_model(model, representation),
            "representation": representation,
            "pipeline_version": PIPELINE_VERSION,
            "prompt_version": PROMPT_VERSION,
            "num_ctx": num_ctx,
            "input_sha256": package_manifest["input_sha256"][representation],
            "oracle_free_design_sha256": package_manifest["oracle_free_design_sha256"],
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "prompt_utf8_bytes": len(prompt.encode()),
            "selection": selection,
            "graph_result": graph_result,
            "diagnostics": diagnostics,
            "raw_response": response.content,
            "ollama_metadata": response.metadata,
            "timing_ms": {
                "llm_wall": llm_wall_ms,
                "graph_pipeline": graph_ms,
                "end_to_end": (time.perf_counter_ns() - started) / 1_000_000,
            },
            "oracle_file_read": False,
            "metrics_generated": False,
        }
        record_path.parent.mkdir(parents=True, exist_ok=True)
        with record_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        existing[row["scenario_id"]] = record
        completed += 1
    prediction_manifest = {
        "prediction_id": f"{PACKAGE_ID}-{rich_load_mode_for_model(model, representation).upper()}-PREDICTIONS-2.4",
        "pipeline_version": PIPELINE_VERSION,
        "prompt_version": PROMPT_VERSION,
        "package_id": PACKAGE_ID,
        "representation": representation,
        "input_sha256": package_manifest["input_sha256"][representation],
        "oracle_free_design_sha256": package_manifest["oracle_free_design_sha256"],
        "prediction_file": PREDICTION_FILE,
        "prediction_sha256": _sha256(record_path),
        "scenario_count": len(inputs),
        "model": model,
        "mode": rich_load_mode_for_model(model, representation),
        "seed": seed,
        "max_tokens": max_tokens,
        "num_ctx": num_ctx,
        "llm_call_count": completed,
        "oracle_file_read": False,
        "metrics_generated": False,
        "prediction_complete": completed == len(inputs),
        "posthoc_tuning_allowed": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / PREDICTION_MANIFEST).write_text(json.dumps(prediction_manifest, indent=2) + "\n", encoding="utf-8")
    return prediction_manifest


def score_rich_load_predictions(
    package_dir: str | Path = DEFAULT_PACKAGE,
    prediction_dir: str | Path = DEFAULT_PREDICTIONS,
    output_dir: str | Path = DEFAULT_SCORES,
) -> dict[str, Any]:
    prediction_dir = Path(prediction_dir)
    prediction_manifest = json.loads((prediction_dir / PREDICTION_MANIFEST).read_text(encoding="utf-8"))
    representation = prediction_manifest["representation"]
    inputs, _, package_manifest = _load_package(package_dir, representation)
    package = Path(package_dir)
    oracle_path = package / package_manifest["oracle_file"]
    if _sha256(oracle_path) != package_manifest["oracle_sha256"]:
        raise ValueError("Rich-load oracle-reference hash mismatch")
    record_path = prediction_dir / prediction_manifest["prediction_file"]
    prediction_hash = _sha256(record_path)
    model, num_ctx = prediction_manifest["model"], prediction_manifest["num_ctx"]
    if (
        prediction_manifest.get("prediction_sha256") != prediction_hash
        or prediction_manifest.get("pipeline_version") != PIPELINE_VERSION
        or prediction_manifest.get("input_sha256") != package_manifest["input_sha256"][representation]
        or prediction_manifest.get("oracle_free_design_sha256") != package_manifest["oracle_free_design_sha256"]
        or prediction_manifest.get("llm_call_count") != package_manifest["scenario_count"]
        or not prediction_manifest.get("prediction_complete")
    ):
        raise ValueError("Frozen rich-load prediction identity or hash mismatch")
    records = _read_existing(
        record_path, model, representation, package_manifest, num_ctx,
        {row["scenario_id"] for row in inputs},
    )
    oracles = {row["scenario_id"]: row for row in _read_jsonl(oracle_path)}
    if set(records) != set(oracles):
        raise ValueError("Rich-load prediction/oracle scenario mismatch")
    scored_rows = []
    for scenario_id in sorted(oracles):
        oracle, record = oracles[scenario_id], records[scenario_id]
        predicted = record["selection"]["selected_candidate_ids"] if record["selection"]["action"] == "report" else []
        expected = oracle["intended_candidate_ids"]
        metadata, timing = record["ollama_metadata"], record["timing_ms"]
        total_ns, load_ns = metadata.get("total_duration"), metadata.get("load_duration")
        scored_rows.append({
            "scenario_id": scenario_id,
            "representation": representation,
            "candidate_count": oracle["candidate_count"],
            "target_position": oracle["target_position"],
            "expected_action": oracle["expected_action"],
            "predicted_action": record["selection"]["action"],
            "expected_ids": expected,
            "predicted_ids": predicted,
            "candidate_exact": record["selection"]["action"] == oracle["expected_action"] and set(predicted) == set(expected),
            "action_correct": record["selection"]["action"] == oracle["expected_action"],
            "root_exact": set(record["graph_result"]["root_node_ids"]) == set(oracle["root_node_ids"]),
            "impact_exact": set(record["graph_result"]["affected_node_ids"]) == set(oracle["affected_node_ids"]),
            "rejected_output": record["selection"]["action"] == "rejected",
            "prompt_utf8_bytes": record["prompt_utf8_bytes"],
            "prompt_tokens": metadata.get("prompt_eval_count"),
            "output_tokens": metadata.get("eval_count"),
            "llm_wall_seconds": timing["llm_wall"] / 1000,
            "ollama_total_seconds": total_ns / 1e9 if total_ns is not None else None,
            "ollama_load_seconds": load_ns / 1e9 if load_ns is not None else None,
            "ollama_processing_seconds": (total_ns - load_ns) / 1e9 if total_ns is not None and load_ns is not None else None,
            "prompt_eval_seconds": metadata.get("prompt_eval_duration") / 1e9 if metadata.get("prompt_eval_duration") is not None else None,
            "generation_seconds": metadata.get("eval_duration") / 1e9 if metadata.get("eval_duration") is not None else None,
            "graph_pipeline_seconds": timing["graph_pipeline"] / 1000,
            "end_to_end_seconds": timing["end_to_end"] / 1000,
            "diagnostic_error": record["diagnostics"].get("error", ""),
        })
    groups = [
        _group_metrics([row for row in scored_rows if row["candidate_count"] == count], count)
        for count in package_manifest["candidate_counts"]
    ]
    aggregate = {
        "evaluation_id": f"{PACKAGE_ID}-{prediction_manifest['mode'].upper()}-SCORE-2.4",
        "pipeline_version": PIPELINE_VERSION,
        "model": model,
        "mode": prediction_manifest["mode"],
        "representation": representation,
        "num_ctx": num_ctx,
        "scenario_count": len(scored_rows),
        "by_candidate_count": groups,
        "overall": _group_metrics(scored_rows, "overall"),
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation_metrics.json").write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
    with (output / "evaluation_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(groups[0]))
        writer.writeheader()
        writer.writerows(groups)
    flat = [{**row, "expected_ids": "|".join(row["expected_ids"]), "predicted_ids": "|".join(row["predicted_ids"])} for row in scored_rows]
    with (output / "scenario_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    evaluation_manifest = {
        "evaluation_id": aggregate["evaluation_id"],
        "pipeline_version": PIPELINE_VERSION,
        "package_id": PACKAGE_ID,
        "representation": representation,
        "input_sha256": package_manifest["input_sha256"][representation],
        "oracle_free_design_sha256": package_manifest["oracle_free_design_sha256"],
        "oracle_sha256": package_manifest["oracle_sha256"],
        "prediction_sha256": prediction_hash,
        "prediction_file_unchanged_during_scoring": _sha256(record_path) == prediction_hash,
        "oracle_loaded_only_by_scoring_command": True,
        "oracle_correction_performed": False,
        "metric_generation": "deterministic_offline",
    }
    (output / "evaluation_manifest.json").write_text(json.dumps(evaluation_manifest, indent=2) + "\n", encoding="utf-8")
    return aggregate
