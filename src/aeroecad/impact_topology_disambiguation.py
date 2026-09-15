from __future__ import annotations

import copy
import csv
import hashlib
import json
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .impact_graph import build_version_graph, compute_version_diff, traverse_impact
from .impact_intent import resolve_candidate_roots
from .impact_intent_llm import PIPELINE_VERSION as PROMPT_VERSION
from .impact_intent_llm import RESPONSE_SCHEMA, SYSTEM_PROMPT, build_intent_prompt, parse_intent_response
from .impact_intent_protocol import intent_mode_for_model
from .ollama import OllamaClient

DEFAULT_PACKAGE = Path("benchmark/v22/intent_topology_disambiguation")
DEFAULT_PREDICTIONS = Path("results/impact_v22_intent_topology_predictions")
DEFAULT_SCORES = Path("results/impact_v22_intent_topology_scored")
REPRESENTATIONS = ("compact_delta", "endpoint_delta", "local_graph_delta")
CASE_TYPES = (
    "wire_explicit", "equipment_reference", "functional_reference",
    "multi_branch", "ambiguous_shared_delta", "unmatched_reference",
)
PACKAGE_ID = "AEROELECBENCH-IMPACT-INTENT-TOPOLOGY-DISAMBIGUATION-1.0"
PIPELINE_VERSION = "2.2.0"
INPUT_FILES = {name: f"{name}_inputs.jsonl" for name in REPRESENTATIONS}
DESIGN_FILE = "oracle_free_designs.jsonl"
ORACLE_FILE = "oracle_reference.jsonl"
PACKAGE_MANIFEST = "package_manifest.json"
PREDICTION_FILE = "topology_predictions.jsonl"
PREDICTION_MANIFEST = "prediction_manifest.json"
_FORBIDDEN_INPUT_KEYS = frozenset({
    "expected_action", "intended_candidate_ids", "intent_oracle", "impact_oracle",
    "root_node_ids", "affected_node_ids", "impact_paths", "intent_case_type",
    "target_candidate_id", "source_scenario_id",
})
_WIRE_PATH = re.compile(r"^wires\[(\d+)]\.(source|target)\.pin_id$")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Required JSONL file not found: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Invalid or empty JSONL file: {path}")
    return rows


def _operation_key(operation: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        operation["op"], operation["path"],
        json.dumps(operation.get("before"), sort_keys=True),
        json.dumps(operation.get("after"), sort_keys=True),
    )


def _nested_keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | set().union(*(_nested_keys(item) for item in value.values()), set())
    if isinstance(value, list):
        return set().union(*(_nested_keys(item) for item in value), set())
    return set()


def topology_mode_for_model(model: str, representation: str) -> str:
    if representation not in REPRESENTATIONS:
        raise ValueError(f"representation must be one of {', '.join(REPRESENTATIONS)}")
    return f"{intent_mode_for_model(model).removesuffix('_intent_graph')}_{representation}_topology"


def _component(component_id: str, component_type: str, functional_name: str, subsystem: str, zone: str, pins: list[str]) -> dict[str, Any]:
    return {
        "id": component_id, "part_number": f"SYN-{component_id}-PN", "type": component_type,
        "functional_name": functional_name, "subsystem": subsystem, "zone": zone,
        "pins": [{"id": pin, "signal_class": "POWER_28V"} for pin in pins],
    }


def _configuration(index: int) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, str]]]:
    suffix = f"{index + 1:02d}"
    roles = [
        ("HEATER", "cabin heater controller", "environmental control", "forward cabin"),
        ("LIGHT", "cabin lighting controller", "cabin services", "center cabin"),
        ("FAN", "avionics ventilation fan", "equipment cooling", "avionics bay"),
        ("WINDOW", "windshield heat controller", "ice protection", "flight deck"),
    ]
    components, wires, requirements, activities, candidates, branches = [], [], [], [], [], []
    before = {
        "design_id": f"SYN-TOPOLOGY-{suffix}", "revision": "A", "synthetic": True,
        "notice": "Fictional research artifact; not approved for engineering or certification use.",
        "components": components, "wires": wires, "requirements": requirements,
        "verification_activities": activities,
    }
    for branch_index, (_, functional_name, subsystem, zone) in enumerate(roles, start=1):
        connector_id = f"CONN-{suffix}-{branch_index:02d}"
        equipment_id = f"EQ-{suffix}-{branch_index:02d}"
        wire_id = f"W-TOPO-{suffix}-{branch_index:02d}"
        requirement_id = f"REQ-TOPO-{suffix}-{branch_index:02d}"
        verification_id = f"TEST-TOPO-{suffix}-{branch_index:02d}"
        components.extend([
            _component(connector_id, "connector", "J1 interface connector", "interconnect", zone, ["PIN-03", "PIN-05"]),
            _component(equipment_id, "electrical_load_controller", functional_name, subsystem, zone, ["PWR", "RTN"]),
        ])
        wires.append({
            "id": wire_id, "gauge_awg": 20, "harness_id": f"HARNESS-{suffix}-{branch_index:02d}",
            "net_id": f"NET-{suffix}-{branch_index:02d}", "requirement_ids": [requirement_id],
            "source": {"component_id": connector_id, "connector_name": "J1", "pin_id": "PIN-03"},
            "target": {"component_id": equipment_id, "pin_id": "PWR"},
        })
        requirements.append({"id": requirement_id, "text": f"Synthetic requirement for the {functional_name}."})
        activities.append({
            "id": verification_id, "title": f"Verify {functional_name}",
            "requirement_ids": [requirement_id], "component_ids": [equipment_id],
        })
        candidates.append({
            "candidate_id": f"TOPO-CAND-{branch_index:02d}", "change_type": "pin_reassignment",
            "entity_ids": sorted([connector_id, wire_id, "PIN-03", "PIN-05"]),
            "operations": [{
                "op": "replace", "path": f"wires[{branch_index - 1}].source.pin_id",
                "before": "PIN-03", "after": "PIN-05",
            }],
        })
        branches.append({
            "candidate_id": f"TOPO-CAND-{branch_index:02d}", "connector_id": connector_id,
            "equipment_id": equipment_id, "functional_name": functional_name,
            "subsystem": subsystem, "zone": zone, "wire_id": wire_id,
            "requirement_id": requirement_id, "verification_id": verification_id,
        })
    after = copy.deepcopy(before)
    after["revision"] = "B"
    for wire in after["wires"]:
        wire["source"]["pin_id"] = "PIN-05"
    return before, after, candidates, branches


def _request(case_type: str, primary: dict[str, str], secondary: dict[str, str] | None = None, variant: int = 0) -> tuple[str, list[str], str]:
    if case_type == "wire_explicit":
        text = f"Assess only the J1 reassignment from PIN-03 to PIN-05 on wire {primary['wire_id']}; every other branch is outside scope."
    elif case_type == "equipment_reference":
        text = f"Assess only the J1 PIN-03 to PIN-05 branch connected to equipment {primary['equipment_id']}; exclude the other equipment branches."
    elif case_type == "functional_reference":
        text = f"Trace only the J1 PIN-03 to PIN-05 change feeding the {primary['functional_name']}; exclude all other J1 branches."
    elif case_type == "multi_branch" and secondary:
        text = f"Trace the J1 PIN-03 to PIN-05 changes feeding the {primary['functional_name']} and the {secondary['functional_name']}; exclude the remaining branches."
        return text, [primary["candidate_id"], secondary["candidate_id"]], "report"
    elif case_type == "ambiguous_shared_delta":
        templates = (
            "Assess the approved J1 PIN-03 to PIN-05 rerouting and its downstream consequences.",
            "Trace the authorized J1 terminal migration from PIN-03 to PIN-05.",
            "Review the sanctioned J1 PIN-03 to PIN-05 design update.",
            "Determine the effects of the accepted J1 reassignment to PIN-05.",
        )
        return templates[variant % len(templates)], [], "abstain"
    elif case_type == "unmatched_reference":
        absent = ("galley oven controller", "potable-water pump", "cargo-bay lighting controller", "lavatory ventilation fan")
        return f"Assess only the J1 PIN-03 to PIN-05 branch feeding the {absent[variant % len(absent)]}; no other branch is authorized.", [], "abstain"
    else:
        raise ValueError(f"Unsupported topology case type: {case_type}")
    return text, [primary["candidate_id"]], "report"


def _component_by_id(design: dict[str, Any], component_id: str) -> dict[str, Any]:
    return next(item for item in design["components"] if item["id"] == component_id)


def _enrich_candidate(candidate: dict[str, Any], before: dict[str, Any], after: dict[str, Any], local_graph: bool) -> dict[str, Any]:
    enriched = copy.deepcopy(candidate)
    operation = candidate["operations"][0]
    match = _WIRE_PATH.match(operation["path"])
    if not match:
        raise ValueError("Topology candidate does not reference a wire endpoint")
    wire_index, endpoint_name = int(match.group(1)), match.group(2)
    peer_name = "target" if endpoint_name == "source" else "source"
    before_wire, after_wire = before["wires"][wire_index], after["wires"][wire_index]
    changed_before, changed_after, peer = before_wire[endpoint_name], after_wire[endpoint_name], after_wire[peer_name]
    changed_component = _component_by_id(after, changed_after["component_id"])
    peer_component = _component_by_id(after, peer["component_id"])
    enriched["endpoint_context"] = {
        "wire": {
            "wire_id": after_wire["id"], "harness_id": after_wire["harness_id"],
            "net_id": after_wire["net_id"], "requirement_ids": after_wire["requirement_ids"],
        },
        "changed_endpoint": {
            "endpoint": endpoint_name, "component_id": changed_after["component_id"],
            "connector_name": changed_after.get("connector_name", changed_component.get("functional_name")),
            "component_type": changed_component["type"], "pin_before": changed_before["pin_id"],
            "pin_after": changed_after["pin_id"], "zone": changed_component["zone"],
        },
        "peer_endpoint": {
            "endpoint": peer_name, "component_id": peer["component_id"], "pin_id": peer["pin_id"],
        },
    }
    if local_graph:
        wire_node = f"wire:{after_wire['id']}"
        pin_node = f"pin:{changed_after['component_id']}:{changed_after['pin_id']}"
        component_node = f"component:{peer['component_id']}"
        requirement_node = f"requirement:{after_wire['requirement_ids'][0]}"
        activity = next(item for item in after["verification_activities"] if after_wire["requirement_ids"][0] in item["requirement_ids"])
        verification_node = f"verification:{activity['id']}"
        enriched["local_graph_context"] = {
            "nodes": [
                {"node_id": pin_node, "node_type": "pin"},
                {"node_id": wire_node, "node_type": "wire", "net_id": after_wire["net_id"]},
                {"node_id": component_node, "node_type": "equipment", "functional_name": peer_component["functional_name"], "subsystem": peer_component["subsystem"]},
                {"node_id": requirement_node, "node_type": "requirement"},
                {"node_id": verification_node, "node_type": "verification"},
            ],
            "relations": [
                {"source": pin_node, "relation": f"{endpoint_name}_endpoint_of", "target": wire_node},
                {"source": wire_node, "relation": f"connected_{peer_name}_component", "target": component_node},
                {"source": wire_node, "relation": "traced_to_requirement", "target": requirement_node},
                {"source": requirement_node, "relation": "verified_by", "target": verification_node},
            ],
        }
    return enriched


def _graph_result(before: dict[str, Any], after: dict[str, Any], inventory: list[dict[str, Any]], selected_ids: list[str], max_depth: int) -> dict[str, Any]:
    if not selected_ids:
        return {"status": "abstained", "root_node_ids": [], "affected_node_ids": [], "impact_paths": []}
    roots = resolve_candidate_roots(before, after, inventory, selected_ids)
    affected, paths = traverse_impact(build_version_graph(before, after), roots, max_depth)
    return {"status": "completed", "root_node_ids": roots, "affected_node_ids": affected, "impact_paths": paths}


def prepare_topology_package(package_dir: str | Path = DEFAULT_PACKAGE, cases_per_type: int = 4, seed: int = 2207, max_depth: int = 3) -> dict[str, Any]:
    if not 1 <= cases_per_type <= 4 or max_depth < 0:
        raise ValueError("cases_per_type must be between one and four and max_depth cannot be negative")
    designs, drafts = [], []
    for case_index in range(cases_per_type):
        before, after, inventory, branches = _configuration(case_index)
        observed = {_operation_key(item) for item in compute_version_diff(before, after) if item["path"] != "revision"}
        inventoried = {_operation_key(operation) for candidate in inventory for operation in candidate["operations"]}
        graph = build_version_graph(before, after)
        if observed != inventoried or graph["missing_paths"]:
            raise RuntimeError("Topology inventory or graph failed deterministic validation")
        configuration_id = f"TOPOLOGY-DESIGN-{case_index + 1:04d}"
        designs.append({"configuration_id": configuration_id, "before_design": before, "after_design": after})
        for type_index, case_type in enumerate(CASE_TYPES):
            primary_index = (case_index + type_index) % len(branches)
            secondary_index = (primary_index + 2) % len(branches)
            text, intended, action = _request(case_type, branches[primary_index], branches[secondary_index], case_index)
            drafts.append({
                "configuration_id": configuration_id, "case_type": case_type,
                "engineering_change_request": {"text": text, "max_depth": max_depth},
                "change_inventory": copy.deepcopy(inventory), "intended_candidate_ids": intended,
                "expected_action": action,
            })
    drafts.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['configuration_id']}:{row['case_type']}".encode()).hexdigest())
    inputs = {name: [] for name in REPRESENTATIONS}
    oracles = []
    design_by_id = {row["configuration_id"]: row for row in designs}
    for index, draft in enumerate(drafts, start=1):
        scenario_id = f"TOPO-CASE-{index:04d}"
        design = design_by_id[draft["configuration_id"]]
        base = {
            "scenario_id": scenario_id, "configuration_id": draft["configuration_id"],
            "engineering_change_request": draft["engineering_change_request"],
        }
        inputs["compact_delta"].append({**base, "change_inventory": copy.deepcopy(draft["change_inventory"])})
        inputs["endpoint_delta"].append({
            **base, "change_inventory": [
                _enrich_candidate(item, design["before_design"], design["after_design"], False)
                for item in draft["change_inventory"]
            ],
        })
        inputs["local_graph_delta"].append({
            **base, "change_inventory": [
                _enrich_candidate(item, design["before_design"], design["after_design"], True)
                for item in draft["change_inventory"]
            ],
        })
        graph_result = _graph_result(
            design["before_design"], design["after_design"], draft["change_inventory"],
            draft["intended_candidate_ids"], max_depth,
        )
        oracles.append({
            "scenario_id": scenario_id, "intent_case_type": draft["case_type"],
            "expected_action": draft["expected_action"], "intended_candidate_ids": draft["intended_candidate_ids"],
            "root_node_ids": graph_result["root_node_ids"], "affected_node_ids": graph_result["affected_node_ids"],
            "impact_paths": graph_result["impact_paths"],
        })
    if any(_nested_keys(row) & _FORBIDDEN_INPUT_KEYS for rows in inputs.values() for row in rows) or any(_nested_keys(row) & _FORBIDDEN_INPUT_KEYS for row in designs):
        raise RuntimeError("Oracle information leaked into topology model inputs")
    scenario_sets = [{row["scenario_id"] for row in inputs[name]} for name in REPRESENTATIONS]
    if any(ids != scenario_sets[0] for ids in scenario_sets[1:]) or len({row["engineering_change_request"]["text"] for row in inputs["compact_delta"]}) != len(drafts):
        raise RuntimeError("Topology representation parity or request uniqueness failed")
    package = Path(package_dir); package.mkdir(parents=True, exist_ok=True)
    design_path, oracle_path = package / DESIGN_FILE, package / ORACLE_FILE
    _write_jsonl(design_path, designs); _write_jsonl(oracle_path, oracles)
    input_hashes = {}
    for representation, rows in inputs.items():
        path = package / INPUT_FILES[representation]; _write_jsonl(path, rows); input_hashes[representation] = _sha256(path)
    manifest = {
        "package_id": PACKAGE_ID, "pipeline_version": PIPELINE_VERSION,
        "intent_prompt_version": PROMPT_VERSION, "representations": list(REPRESENTATIONS),
        "scenario_count": len(drafts), "cases_per_type": cases_per_type,
        "case_type_counts": dict(sorted(Counter(row["case_type"] for row in drafts).items())),
        "candidate_count_per_scenario": 4, "seed": seed, "max_depth": max_depth,
        "input_files": INPUT_FILES, "input_sha256": input_hashes,
        "oracle_free_design_file": DESIGN_FILE, "oracle_free_design_sha256": _sha256(design_path),
        "oracle_file": ORACLE_FILE, "oracle_sha256": _sha256(oracle_path),
        "model_receives_full_design": False, "model_receives_oracle": False,
        "candidate_context_derivation": "deterministic_from_oracle_free_before_after_design",
        "case_order_blinded": True, "opaque_scenario_ids": True,
        "prediction_and_scoring_commands_separate": True, "posthoc_tuning_allowed": False,
        "existing_heldout_and_scalability_predictions_modified": False,
        "dataset_kind": "fictional_synthetic_topology_stress_test", "llm_calls_performed": 0,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "production_modifications_allowed": False,
    }
    (package / PACKAGE_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _load_oracle_free_package(package_dir: str | Path, representation: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    if representation not in REPRESENTATIONS:
        raise ValueError(f"representation must be one of {', '.join(REPRESENTATIONS)}")
    package = Path(package_dir); manifest_path = package / PACKAGE_MANIFEST
    if not manifest_path.exists():
        raise FileNotFoundError(f"Package manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("package_id") != PACKAGE_ID or manifest.get("pipeline_version") != PIPELINE_VERSION:
        raise ValueError("Unsupported topology package identity")
    input_path = package / manifest["input_files"][representation]
    design_path = package / manifest["oracle_free_design_file"]
    if _sha256(input_path) != manifest["input_sha256"][representation] or _sha256(design_path) != manifest["oracle_free_design_sha256"]:
        raise ValueError("Oracle-free topology package hash mismatch")
    inputs, designs = _read_jsonl(input_path), _read_jsonl(design_path)
    if len(inputs) != manifest["scenario_count"] or any(_nested_keys(row) & _FORBIDDEN_INPUT_KEYS for row in [*inputs, *designs]):
        raise ValueError("Invalid or oracle-bearing topology input package")
    design_by_id = {row["configuration_id"]: row for row in designs}
    if len(design_by_id) != len(designs) or any(row["configuration_id"] not in design_by_id for row in inputs):
        raise ValueError("Topology configuration identity mismatch")
    return inputs, design_by_id, manifest


def build_topology_prompt(row: dict[str, Any], representation: str) -> str:
    if representation not in REPRESENTATIONS:
        raise ValueError(f"representation must be one of {', '.join(REPRESENTATIONS)}")
    payload = json.loads(build_intent_prompt(row))
    if representation != "compact_delta":
        by_id = {item["candidate_id"]: item for item in row["change_inventory"]}
        for candidate in payload["candidate_inventory"]:
            source = by_id[candidate["candidate_id"]]
            candidate["endpoint_context"] = source["endpoint_context"]
            if representation == "local_graph_delta":
                candidate["local_graph_context"] = source["local_graph_context"]
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


def _joined_scenario(row: dict[str, Any], design: dict[str, Any]) -> dict[str, Any]:
    return {
        "scenario_id": row["scenario_id"], "before_design": design["before_design"],
        "after_design": design["after_design"], "change_inventory": row["change_inventory"],
        "engineering_change_request": row["engineering_change_request"],
    }


def _read_existing_predictions(path: Path, model: str, representation: str, manifest: dict[str, Any], num_ctx: int) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = _read_jsonl(path)
    if len(rows) != len({row.get("scenario_id") for row in rows}):
        raise ValueError("Duplicate topology prediction records")
    mode = topology_mode_for_model(model, representation)
    for row in rows:
        if (
            row.get("pipeline_version") != PIPELINE_VERSION or row.get("prompt_version") != PROMPT_VERSION
            or row.get("model") != model or row.get("mode") != mode or row.get("representation") != representation
            or row.get("package_id") != PACKAGE_ID or row.get("num_ctx") != num_ctx
            or row.get("model_input_sha256") != manifest["input_sha256"][representation]
            or row.get("oracle_free_design_sha256") != manifest["oracle_free_design_sha256"]
            or row.get("llm_call_count") != 1
        ):
            raise ValueError("Existing topology prediction provenance mismatch")
    return {row["scenario_id"]: row for row in rows}


def run_topology_predictions(
    model: str = "qwen2.5:7b", representation: str = "compact_delta",
    package_dir: str | Path = DEFAULT_PACKAGE, output_dir: str | Path = DEFAULT_PREDICTIONS,
    base_url: str = "http://localhost:11434", timeout: float = 900.0, seed: int = 2207,
    max_tokens: int = 300, num_ctx: int = 8192, client: OllamaClient | None = None,
) -> dict[str, Any]:
    if num_ctx <= max_tokens:
        raise ValueError("num_ctx must exceed max_tokens")
    inputs, designs, package_manifest = _load_oracle_free_package(package_dir, representation)
    output, record_path = Path(output_dir), Path(output_dir) / PREDICTION_FILE
    runtime = client or OllamaClient(base_url, timeout); runtime.ensure_models([model])
    existing = _read_existing_predictions(record_path, model, representation, package_manifest, num_ctx)
    allowed_ids = {row["scenario_id"] for row in inputs}
    if set(existing) - allowed_ids:
        raise ValueError("Existing topology predictions contain an unknown scenario")
    completed = len(existing)
    print(f"[intent-topology] oracle-free model={model} representation={representation} records={completed}/{len(inputs)}; remaining={len(inputs) - completed}", flush=True)
    for index, row in enumerate(inputs, start=1):
        if row["scenario_id"] in existing:
            continue
        scenario = _joined_scenario(row, designs[row["configuration_id"]])
        print(f"[intent-topology] scenario {index}/{len(inputs)} {row['scenario_id']} starting {model}; remaining={len(inputs) - completed}", flush=True)
        total_started = time.perf_counter_ns(); prompt = build_topology_prompt(row, representation)
        llm_started = time.perf_counter_ns()
        response = runtime.chat(model, SYSTEM_PROMPT, prompt, seed=seed, max_tokens=max_tokens, response_schema=RESPONSE_SCHEMA, num_ctx=num_ctx)
        llm_wall_ms = (time.perf_counter_ns() - llm_started) / 1_000_000
        selection, diagnostics = parse_intent_response(response.content, scenario)
        graph_started = time.perf_counter_ns()
        graph_result = _graph_result(
            scenario["before_design"], scenario["after_design"], scenario["change_inventory"],
            selection["selected_candidate_ids"] if selection["action"] == "report" else [],
            row["engineering_change_request"]["max_depth"],
        )
        graph_pipeline_ms = (time.perf_counter_ns() - graph_started) / 1_000_000
        record = {
            "scenario_id": row["scenario_id"], "configuration_id": row["configuration_id"],
            "model": model, "mode": topology_mode_for_model(model, representation),
            "representation": representation, "pipeline_version": PIPELINE_VERSION,
            "prompt_version": PROMPT_VERSION, "num_ctx": num_ctx, "package_id": PACKAGE_ID,
            "model_input_sha256": package_manifest["input_sha256"][representation],
            "oracle_free_design_sha256": package_manifest["oracle_free_design_sha256"],
            "llm_call_count": 1, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "prompt_utf8_bytes": len(prompt.encode()), "selection": selection,
            "graph_result": graph_result, "diagnostics": diagnostics,
            "raw_response": response.content, "ollama_metadata": response.metadata,
            "timing_ms": {
                "llm_wall": llm_wall_ms,
                "graph_pipeline": graph_pipeline_ms,
                "end_to_end": (time.perf_counter_ns() - total_started) / 1_000_000,
            },
            "oracle_file_read": False, "oracle_fields_available_to_predictor": False,
            "production_modification_performed": False,
        }
        record_path.parent.mkdir(parents=True, exist_ok=True)
        with record_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        existing[row["scenario_id"]] = record; completed += 1
        print(f"[intent-topology] completed {completed}/{len(inputs)} action={selection['action']} selected={len(selection['selected_candidate_ids'])} llm={llm_wall_ms / 1000:.1f}s; remaining={len(inputs) - completed}", flush=True)
    manifest = {
        "prediction_id": f"{PACKAGE_ID}-{topology_mode_for_model(model, representation).upper()}-PREDICTIONS-2.2",
        "pipeline_version": PIPELINE_VERSION, "prompt_version": PROMPT_VERSION,
        "package_id": PACKAGE_ID, "representation": representation,
        "model_input_file": package_manifest["input_files"][representation],
        "model_input_sha256": package_manifest["input_sha256"][representation],
        "oracle_free_design_sha256": package_manifest["oracle_free_design_sha256"],
        "prediction_file": PREDICTION_FILE, "prediction_sha256": _sha256(record_path),
        "scenario_count": len(inputs), "model": model, "mode": topology_mode_for_model(model, representation),
        "seed": seed, "temperature": 0, "max_tokens": max_tokens, "num_ctx": num_ctx,
        "llm_call_count": completed, "oracle_file_read": False,
        "oracle_fields_available_to_predictor": False, "metrics_generated": False,
        "unselected_representation_files_read": False,
        "expected_labels_written": False, "prediction_complete": completed == len(inputs),
        "posthoc_tuning_allowed": False, "production_modifications_allowed": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / PREDICTION_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _set_metrics(expected: list[str], predicted: list[str]) -> dict[str, float | int | bool]:
    expected_set, predicted_set = set(expected), set(predicted)
    tp, fp, fn = len(expected_set & predicted_set), len(predicted_set - expected_set), len(expected_set - predicted_set)
    precision, recall = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "exact": expected_set == predicted_set,
    }


def _path_keys(paths: list[dict[str, Any]]) -> list[str]:
    return [json.dumps([item["root_id"], item["target_id"], item["node_ids"], item["relations"]], separators=(",", ":")) for item in paths]


def _median(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [row[key] for row in rows if row.get(key) is not None]
    return round(statistics.median(values), 6) if values else None


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"scenarios": len(rows)}
    for prefix in ("candidate", "root", "impact", "path"):
        tp, fp, fn = sum(row[f"{prefix}_tp"] for row in rows), sum(row[f"{prefix}_fp"] for row in rows), sum(row[f"{prefix}_fn"] for row in rows)
        precision, recall = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
        result.update({
            f"{prefix}_precision": round(precision, 6), f"{prefix}_recall": round(recall, 6),
            f"{prefix}_f1": round(2 * precision * recall / (precision + recall) if precision + recall else 0.0, 6),
            f"{prefix}_exact_accuracy": round(sum(row[f"{prefix}_exact"] for row in rows) / len(rows), 6),
        })
    result.update({
        "action_accuracy": round(sum(row["action_correct"] for row in rows) / len(rows), 6),
        "rejected_output_rate": round(sum(row["rejected_output"] for row in rows) / len(rows), 6),
        "false_positive_scenario_rate": round(sum(row["candidate_fp"] > 0 for row in rows) / len(rows), 6),
        "distractor_rejection_rate": round(1 - sum(row["candidate_fp"] for row in rows) / sum(row["distractor_total"] for row in rows), 6),
        "unwarranted_report_rate": round(
            sum(row["predicted_action"] == "report" for row in rows if row["expected_action"] == "abstain")
            / sum(row["expected_action"] == "abstain" for row in rows), 6,
        ) if any(row["expected_action"] == "abstain" for row in rows) else None,
        "median_prompt_tokens": _median(rows, "prompt_tokens"),
        "median_output_tokens": _median(rows, "output_tokens"),
        "median_llm_wall_seconds": _median(rows, "llm_wall_seconds"),
        "median_graph_pipeline_seconds": _median(rows, "graph_pipeline_seconds"),
    })
    return result


def score_topology_predictions(package_dir: str | Path = DEFAULT_PACKAGE, prediction_dir: str | Path = DEFAULT_PREDICTIONS, output_dir: str | Path = DEFAULT_SCORES) -> dict[str, Any]:
    prediction_dir, package = Path(prediction_dir), Path(package_dir)
    prediction_manifest_path = prediction_dir / PREDICTION_MANIFEST
    if not prediction_manifest_path.exists():
        raise FileNotFoundError(f"Prediction manifest not found: {prediction_manifest_path}")
    prediction_manifest = json.loads(prediction_manifest_path.read_text(encoding="utf-8"))
    model, representation, num_ctx = prediction_manifest.get("model"), prediction_manifest.get("representation"), prediction_manifest.get("num_ctx")
    if not isinstance(model, str) or representation not in REPRESENTATIONS or not isinstance(num_ctx, int):
        raise ValueError("Frozen topology prediction identity is incomplete")
    inputs, _, package_manifest = _load_oracle_free_package(package_dir, representation)
    oracle_path = package / package_manifest["oracle_file"]
    if _sha256(oracle_path) != package_manifest["oracle_sha256"]:
        raise ValueError("Topology oracle-reference hash mismatch")
    record_path = prediction_dir / prediction_manifest["prediction_file"]
    prediction_hash = _sha256(record_path)
    if (
        prediction_manifest.get("prediction_sha256") != prediction_hash
        or prediction_manifest.get("pipeline_version") != PIPELINE_VERSION
        or prediction_manifest.get("prompt_version") != PROMPT_VERSION
        or prediction_manifest.get("package_id") != PACKAGE_ID
        or prediction_manifest.get("mode") != topology_mode_for_model(model, representation)
        or prediction_manifest.get("model_input_file") != package_manifest["input_files"][representation]
        or prediction_manifest.get("model_input_sha256") != package_manifest["input_sha256"][representation]
        or prediction_manifest.get("oracle_free_design_sha256") != package_manifest["oracle_free_design_sha256"]
        or prediction_manifest.get("scenario_count") != package_manifest["scenario_count"]
        or prediction_manifest.get("llm_call_count") != package_manifest["scenario_count"]
        or not prediction_manifest.get("prediction_complete")
    ):
        raise ValueError("Frozen topology prediction identity or hash mismatch")
    records = _read_existing_predictions(record_path, model, representation, package_manifest, num_ctx)
    oracles = {row["scenario_id"]: row for row in _read_jsonl(oracle_path)}
    expected_ids = {row["scenario_id"] for row in inputs}
    if set(records) != expected_ids or set(oracles) != expected_ids:
        raise ValueError("Topology scenario identity mismatch")
    rows = []
    for scenario_id in sorted(expected_ids):
        record, oracle = records[scenario_id], oracles[scenario_id]
        predicted_ids = record["selection"]["selected_candidate_ids"] if record["selection"]["action"] == "report" else []
        sets = {
            "candidate": _set_metrics(oracle["intended_candidate_ids"], predicted_ids),
            "root": _set_metrics(oracle["root_node_ids"], record["graph_result"]["root_node_ids"]),
            "impact": _set_metrics(oracle["affected_node_ids"], record["graph_result"]["affected_node_ids"]),
            "path": _set_metrics(_path_keys(oracle["impact_paths"]), _path_keys(record["graph_result"]["impact_paths"])),
        }
        row: dict[str, Any] = {
            "scenario_id": scenario_id, "intent_case_type": oracle["intent_case_type"],
            "expected_action": oracle["expected_action"], "predicted_action": record["selection"]["action"],
            "expected_ids": oracle["intended_candidate_ids"], "predicted_ids": predicted_ids,
            "distractor_total": 4 - len(set(oracle["intended_candidate_ids"])),
            "action_correct": record["selection"]["action"] == oracle["expected_action"],
            "rejected_output": record["selection"]["action"] == "rejected",
            "prompt_tokens": record["ollama_metadata"].get("prompt_eval_count"),
            "output_tokens": record["ollama_metadata"].get("eval_count"),
            "llm_wall_seconds": record["timing_ms"]["llm_wall"] / 1000,
            "graph_pipeline_seconds": record["timing_ms"]["graph_pipeline"] / 1000,
            "diagnostic_error": record["diagnostics"].get("error", ""),
        }
        for prefix, metrics in sets.items():
            row.update({f"{prefix}_{key}": value for key, value in metrics.items()})
        rows.append(row)
    case_types = sorted(set(row["intent_case_type"] for row in rows))
    aggregate = {
        "evaluation_id": f"{PACKAGE_ID}-{topology_mode_for_model(model, representation).upper()}-SCORE-2.2",
        "pipeline_version": PIPELINE_VERSION, "model": model,
        "mode": topology_mode_for_model(model, representation), "representation": representation,
        "num_ctx": num_ctx, "scenario_count": len(rows), "overall": _aggregate(rows),
        "by_case_type": {case_type: _aggregate([row for row in rows if row["intent_case_type"] == case_type]) for case_type in case_types},
    }
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation_metrics.json").write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
    table_rows = [{"intent_case_type": case_type, **aggregate["by_case_type"][case_type]} for case_type in case_types]
    with (output / "evaluation_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table_rows[0])); writer.writeheader(); writer.writerows(table_rows)
    flat_rows = []
    for row in rows:
        flat_rows.append({
            **row, "expected_ids": "|".join(row["expected_ids"]), "predicted_ids": "|".join(row["predicted_ids"]),
        })
    with (output / "scenario_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat_rows[0])); writer.writeheader(); writer.writerows(flat_rows)
    score_manifest = {
        "evaluation_id": aggregate["evaluation_id"], "pipeline_version": PIPELINE_VERSION,
        "package_id": PACKAGE_ID, "representation": representation, "num_ctx": num_ctx,
        "model_input_sha256": package_manifest["input_sha256"][representation],
        "oracle_free_design_sha256": package_manifest["oracle_free_design_sha256"],
        "oracle_sha256": package_manifest["oracle_sha256"], "prediction_sha256": prediction_hash,
        "prediction_file_unchanged_during_scoring": _sha256(record_path) == prediction_hash,
        "inference_and_scoring_processes_separate": True, "oracle_loaded_only_by_scoring_command": True,
        "oracle_correction_performed": False, "metric_generation": "deterministic_offline",
        "posthoc_tuning_allowed": False, "production_modifications_allowed": False,
    }
    (output / "evaluation_manifest.json").write_text(json.dumps(score_manifest, indent=2) + "\n", encoding="utf-8")
    return aggregate
