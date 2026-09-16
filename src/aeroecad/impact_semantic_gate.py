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

from .impact_graph import build_version_graph, compute_version_diff
from .impact_intent_llm import PIPELINE_VERSION as PROMPT_VERSION
from .impact_intent_llm import RESPONSE_SCHEMA, SYSTEM_PROMPT, parse_intent_response
from .impact_intent_protocol import intent_mode_for_model
from .impact_topology_disambiguation import _graph_result, _nested_keys, _path_keys, _set_metrics
from .impact_topology_disambiguation import _read_jsonl, _sha256, _write_jsonl, build_topology_prompt
from .ollama import OllamaClient

DEFAULT_PACKAGE = Path("benchmark/v23/intent_semantic_gate")
DEFAULT_PREDICTIONS = Path("results/impact_v23_intent_gate_predictions")
DEFAULT_SCORES = Path("results/impact_v23_intent_gate_scored")
PACKAGE_ID = "AEROELECBENCH-IMPACT-INTENT-SEMANTIC-GATE-HELDOUT-1.0"
PIPELINE_VERSION = "2.3.0"
GATE_VERSION = "1.0.0"
INPUT_FILE, DESIGN_FILE, ORACLE_FILE = "model_inputs.jsonl", "oracle_free_designs.jsonl", "oracle_reference.jsonl"
PACKAGE_MANIFEST, PREDICTION_FILE, PREDICTION_MANIFEST = "package_manifest.json", "gate_predictions.jsonl", "prediction_manifest.json"
CASE_TYPES = ("wire_explicit", "equipment_reference", "functional_reference", "functional_paraphrased", "multi_branch", "ambiguous_shared_delta", "unmatched_reference")
MODES = ("ungated_llm", "evidence_gate", "gate_only")
GATE_SPEC = {
    "version": GATE_VERSION,
    "anchor_matching": "normalized_exact_phrase",
    "candidate_support": "request_contains_anchor_associated_with_exactly_one_candidate",
    "shared_anchor_policy": "not_distinguishing",
    "llm_report_policy": "retain_only_selected_candidates_with_distinguishing_support",
    "llm_abstain_policy": "preserve_abstention",
    "llm_rejected_policy": "preserve_rejection",
    "candidate_addition_allowed": False,
    "empty_supported_selection": "abstain",
    "oracle_access": False,
}
GATE_SPEC_SHA256 = hashlib.sha256(json.dumps(GATE_SPEC, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
_FORBIDDEN = frozenset({"expected_action", "intended_candidate_ids", "intent_case_type", "root_node_ids", "affected_node_ids", "impact_paths", "source_scenario_id"})
_GENERIC_ANCHORS = frozenset({"report", "abstain", "pin", "wire", "connector", "component", "equipment", "requirement", "verification", "source", "target", "power", "controller"})


def gate_mode_for_model(model: str, mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    return f"{intent_mode_for_model(model).removesuffix('_intent_graph')}_{mode}_semantic_gate"


def _component(component_id: str, component_type: str, name: str, alias: str, subsystem: str, zone: str, pins: list[str]) -> dict[str, Any]:
    return {"id": component_id, "part_number": f"SYN-{component_id}-PN", "type": component_type, "functional_name": name, "aliases": [alias], "subsystem": subsystem, "zone": zone, "pins": [{"id": pin, "signal_class": "POWER_28V"} for pin in pins]}


_ROLE_SETS = (
    (("fuel boost pump controller", "fuel pump control unit", "fuel distribution"), ("emergency lighting controller", "emergency light unit", "cabin safety"), ("pitot heat controller", "air-data probe heater", "air data"), ("avionics cooling blower", "electronics cooling fan", "equipment cooling")),
    (("hydraulic transfer pump controller", "hydraulic pump unit", "hydraulic power"), ("wing inspection light controller", "wing service light unit", "external lighting"), ("windshield defog controller", "flight-deck window defogger", "ice and rain protection"), ("mission computer cooling fan", "mission-system ventilation fan", "equipment cooling")),
    (("potable water pump controller", "drinking-water pump unit", "water system"), ("cargo loading light controller", "cargo service light unit", "cargo handling"), ("drain mast heater controller", "drain outlet heater unit", "ice protection"), ("radar cooling fan", "radar ventilation blower", "surveillance cooling")),
    (("oxygen compressor controller", "oxygen compression unit", "crew oxygen"), ("evacuation path light controller", "escape-route light unit", "emergency systems"), ("battery heater controller", "battery warming unit", "electrical power"), ("inverter cooling fan", "power-converter blower", "electrical cooling")),
    (("galley water pump controller", "galley pump unit", "cabin services"), ("service bay light controller", "maintenance-bay light unit", "service lighting"), ("antenna deicing controller", "antenna ice-protection unit", "communications"), ("navigation computer fan", "navigation-system cooling blower", "navigation cooling")),
)
_CONNECTORS = (("P2", "PIN-07", "PIN-11"), ("X4", "PIN-02", "PIN-08"), ("J7", "PIN-04", "PIN-09"), ("P9", "PIN-06", "PIN-12"), ("X12", "PIN-01", "PIN-10"))
_PARAPHRASES = (
    ("unit that raises pressure in the fuel feed", "controller for the cabin escape illumination", "device warming the air-data probe", "blower ventilating the electronics racks"),
    ("unit moving fluid between hydraulic circuits", "controller illuminating the wing service area", "device clearing moisture from the flight-deck window", "fan cooling the mission-processing computer"),
    ("unit pressurizing the drinking-water line", "controller illuminating the freight loading area", "device preventing ice at the drain outlet", "blower removing heat from the radar"),
    ("unit compressing the crew oxygen supply", "controller illuminating the emergency exit route", "device maintaining battery temperature", "fan cooling the power inverter"),
    ("unit supplying water to the galley", "controller illuminating the maintenance compartment", "device preventing ice accumulation on the antenna", "blower cooling the navigation computer"),
)


def _configuration(index: int) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, str]]]:
    suffix, roles = f"{index + 1:02d}", _ROLE_SETS[index]
    connector_name, pin_before, pin_after = _CONNECTORS[index]
    components: list[dict[str, Any]] = []; wires: list[dict[str, Any]] = []; requirements: list[dict[str, Any]] = []; activities: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []; branches: list[dict[str, str]] = []
    before = {"design_id": f"SYN-GATE-{suffix}", "revision": "A", "synthetic": True, "notice": "Fictional research artifact; not approved for engineering or certification use.", "components": components, "wires": wires, "requirements": requirements, "verification_activities": activities}
    for branch_index, (name, alias, subsystem) in enumerate(roles, start=1):
        connector_id, equipment_id = f"IFACE-{suffix}-{branch_index:02d}", f"UNIT-{suffix}-{branch_index:02d}"
        wire_id, requirement_id, activity_id = f"WIRE-{suffix}-{branch_index:02d}", f"REQ-GATE-{suffix}-{branch_index:02d}", f"VERIFY-GATE-{suffix}-{branch_index:02d}"
        zone = f"ZONE-{branch_index}"
        components.extend([_component(connector_id, "connector", f"{connector_name} interface", connector_name, "interconnect", zone, [pin_before, pin_after]), _component(equipment_id, "electrical_load_controller", name, alias, subsystem, zone, ["PWR", "RTN"])])
        wires.append({"id": wire_id, "gauge_awg": 20, "harness_id": f"HAR-{suffix}-{branch_index:02d}", "net_id": f"NET-GATE-{suffix}-{branch_index:02d}", "requirement_ids": [requirement_id], "source": {"component_id": connector_id, "connector_name": connector_name, "pin_id": pin_before}, "target": {"component_id": equipment_id, "pin_id": "PWR"}})
        requirements.append({"id": requirement_id, "text": f"Synthetic requirement for {name}."})
        activities.append({"id": activity_id, "title": f"Verify {name}", "requirement_ids": [requirement_id], "component_ids": [equipment_id]})
        candidates.append({"candidate_id": f"GATE-CAND-{branch_index:02d}", "change_type": "pin_reassignment", "entity_ids": sorted([connector_id, wire_id, pin_before, pin_after]), "operations": [{"op": "replace", "path": f"wires[{branch_index - 1}].source.pin_id", "before": pin_before, "after": pin_after}]})
        branches.append({"candidate_id": f"GATE-CAND-{branch_index:02d}", "equipment_id": equipment_id, "wire_id": wire_id, "name": name, "alias": alias, "paraphrase": _PARAPHRASES[index][branch_index - 1], "connector_name": connector_name, "pin_before": pin_before, "pin_after": pin_after})
    after = copy.deepcopy(before); after["revision"] = "B"
    for wire in after["wires"]:
        wire["source"]["pin_id"] = pin_after
    return before, after, candidates, branches


def _enrich(candidate: dict[str, Any], before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    enriched = copy.deepcopy(candidate); operation = candidate["operations"][0]
    index = int(re.search(r"wires\[(\d+)]", operation["path"]).group(1))
    old_wire, wire = before["wires"][index], after["wires"][index]
    changed, peer = wire["source"], wire["target"]
    equipment = next(item for item in after["components"] if item["id"] == peer["component_id"])
    requirement_id = wire["requirement_ids"][0]
    activity = next(item for item in after["verification_activities"] if requirement_id in item["requirement_ids"])
    enriched["endpoint_context"] = {"wire": {"wire_id": wire["id"], "harness_id": wire["harness_id"], "net_id": wire["net_id"], "requirement_ids": wire["requirement_ids"]}, "changed_endpoint": {"component_id": changed["component_id"], "connector_name": changed["connector_name"], "pin_before": old_wire["source"]["pin_id"], "pin_after": changed["pin_id"]}, "peer_endpoint": {"component_id": peer["component_id"], "pin_id": peer["pin_id"]}}
    pin_node, wire_node, equipment_node = f"pin:{changed['component_id']}:{changed['pin_id']}", f"wire:{wire['id']}", f"component:{equipment['id']}"
    requirement_node, verification_node = f"requirement:{requirement_id}", f"verification:{activity['id']}"
    enriched["local_graph_context"] = {"nodes": [{"node_id": pin_node, "node_type": "pin"}, {"node_id": wire_node, "node_type": "wire", "net_id": wire["net_id"]}, {"node_id": equipment_node, "node_type": "equipment", "functional_name": equipment["functional_name"], "aliases": equipment["aliases"], "subsystem": equipment["subsystem"]}, {"node_id": requirement_node, "node_type": "requirement"}, {"node_id": verification_node, "node_type": "verification"}], "relations": [{"source": pin_node, "relation": "source_endpoint_of", "target": wire_node}, {"source": wire_node, "relation": "connected_target_component", "target": equipment_node}, {"source": wire_node, "relation": "traced_to_requirement", "target": requirement_node}, {"source": requirement_node, "relation": "verified_by", "target": verification_node}]}
    return enriched


def _request(case_type: str, primary: dict[str, str], secondary: dict[str, str], variant: int) -> tuple[str, list[str], str]:
    connector, before, after = primary["connector_name"], primary["pin_before"], primary["pin_after"]
    if case_type == "wire_explicit":
        return f"Limit assessment to conductor {primary['wire_id']} where {connector} moves from {before} to {after}; exclude every other conductor.", [primary["candidate_id"]], "report"
    if case_type == "equipment_reference":
        return f"Evaluate only the {connector} {before}-to-{after} branch terminating at equipment {primary['equipment_id']}.", [primary["candidate_id"]], "report"
    if case_type == "functional_reference":
        return f"Evaluate only the {connector} terminal migration supplying the {primary['alias']}; no other load is in scope.", [primary["candidate_id"]], "report"
    if case_type == "functional_paraphrased":
        return f"Evaluate only the {connector} terminal migration supplying the {primary['paraphrase']}; exclude every other load.", [primary["candidate_id"]], "report"
    if case_type == "multi_branch":
        return f"Evaluate the {connector} terminal migrations supplying both the {primary['alias']} and the {secondary['alias']}; exclude the remaining loads.", [primary["candidate_id"], secondary["candidate_id"]], "report"
    if case_type == "ambiguous_shared_delta":
        templates = ("Review the released {c} terminal migration from {b} to {a}.", "Assess downstream effects of the authorized {c} reassignment to {a}.", "Trace the approved {c} pin update from {b} to {a}.", "Report the accepted {c} terminal change and its impacts.", "Analyze the sanctioned {c} rerouting to {a}.")
        return templates[variant].format(c=connector, b=before, a=after), [], "abstain"
    absent = ("weather-radar heater unit", "cargo smoke extractor", "satellite modem controller", "lavatory water heater", "tail camera controller")
    return f"Evaluate only the {connector} branch supplying the {absent[variant]}; no alternative load is authorized.", [], "abstain"


def _operation_key(operation: dict[str, Any]) -> tuple[str, str, str, str]:
    return operation["op"], operation["path"], json.dumps(operation.get("before"), sort_keys=True), json.dumps(operation.get("after"), sort_keys=True)


def prepare_gate_package(package_dir: str | Path = DEFAULT_PACKAGE, cases_per_type: int = 5, seed: int = 2309, max_depth: int = 3) -> dict[str, Any]:
    if cases_per_type != 5 or max_depth < 0:
        raise ValueError("The frozen v2.3 protocol requires five cases per type and nonnegative max_depth")
    designs: list[dict[str, Any]] = []; drafts: list[dict[str, Any]] = []
    for index in range(cases_per_type):
        before, after, inventory, branches = _configuration(index)
        observed = {_operation_key(item) for item in compute_version_diff(before, after) if item["path"] != "revision"}
        inventoried = {_operation_key(op) for candidate in inventory for op in candidate["operations"]}
        if observed != inventoried or build_version_graph(before, after)["missing_paths"]:
            raise RuntimeError("Gate benchmark deterministic validation failed")
        configuration_id = f"GATE-DESIGN-{index + 1:04d}"
        designs.append({"configuration_id": configuration_id, "before_design": before, "after_design": after})
        for type_index, case_type in enumerate(CASE_TYPES):
            primary_index = (index + type_index) % 4; secondary_index = (primary_index + 2) % 4
            request, intended, action = _request(case_type, branches[primary_index], branches[secondary_index], index)
            drafts.append({"configuration_id": configuration_id, "case_type": case_type, "engineering_change_request": {"text": request, "max_depth": max_depth}, "change_inventory": [_enrich(item, before, after) for item in inventory], "intended_candidate_ids": intended, "expected_action": action})
    drafts.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['configuration_id']}:{row['case_type']}".encode()).hexdigest())
    design_by_id = {row["configuration_id"]: row for row in designs}; inputs: list[dict[str, Any]] = []; oracles: list[dict[str, Any]] = []
    for index, draft in enumerate(drafts, start=1):
        scenario_id = f"GATE-CASE-{index:04d}"; design = design_by_id[draft["configuration_id"]]
        inputs.append({"scenario_id": scenario_id, "configuration_id": draft["configuration_id"], "engineering_change_request": draft["engineering_change_request"], "change_inventory": draft["change_inventory"]})
        result = _graph_result(design["before_design"], design["after_design"], draft["change_inventory"], draft["intended_candidate_ids"], max_depth)
        oracles.append({"scenario_id": scenario_id, "intent_case_type": draft["case_type"], "expected_action": draft["expected_action"], "intended_candidate_ids": draft["intended_candidate_ids"], "root_node_ids": result["root_node_ids"], "affected_node_ids": result["affected_node_ids"], "impact_paths": result["impact_paths"]})
    if any(_nested_keys(row) & _FORBIDDEN for row in [*inputs, *designs]):
        raise RuntimeError("Oracle information leaked into v2.3 model inputs")
    if len({row["engineering_change_request"]["text"] for row in inputs}) != len(inputs):
        raise RuntimeError("v2.3 requests are not unique")
    package = Path(package_dir); package.mkdir(parents=True, exist_ok=True)
    input_path, design_path, oracle_path = package / INPUT_FILE, package / DESIGN_FILE, package / ORACLE_FILE
    _write_jsonl(input_path, inputs); _write_jsonl(design_path, designs); _write_jsonl(oracle_path, oracles)
    manifest = {"package_id": PACKAGE_ID, "pipeline_version": PIPELINE_VERSION, "intent_prompt_version": PROMPT_VERSION, "gate_version": GATE_VERSION, "gate_spec": GATE_SPEC, "gate_spec_sha256": GATE_SPEC_SHA256, "scenario_count": len(inputs), "cases_per_type": cases_per_type, "case_type_counts": dict(sorted(Counter(row["case_type"] for row in drafts).items())), "candidate_count_per_scenario": 4, "seed": seed, "max_depth": max_depth, "model_input_file": INPUT_FILE, "model_input_sha256": _sha256(input_path), "oracle_free_design_file": DESIGN_FILE, "oracle_free_design_sha256": _sha256(design_path), "oracle_file": ORACLE_FILE, "oracle_sha256": _sha256(oracle_path), "evidence_representation": "local_graph_delta", "model_receives_oracle": False, "gate_receives_oracle": False, "prediction_and_scoring_commands_separate": True, "predecessor_benchmark": "AEROELECBENCH-IMPACT-INTENT-TOPOLOGY-DISAMBIGUATION-1.0", "posthoc_tuning_allowed": False, "heldout": True, "llm_calls_performed": 0, "production_modifications_allowed": False}
    (package / PACKAGE_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _normalize(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))


def _strings(value: Any) -> set[str]:
    if isinstance(value, str):
        normalized = _normalize(value)
        return {normalized} if normalized and normalized not in _GENERIC_ANCHORS else set()
    if isinstance(value, dict):
        return set().union(*(_strings(item) for item in value.values()), set())
    if isinstance(value, list):
        return set().union(*(_strings(item) for item in value), set())
    return set()


def apply_evidence_gate(request: str, inventory: list[dict[str, Any]], selection: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    request_normalized = f" {_normalize(request)} "; candidate_anchors: dict[str, set[str]] = {}
    for candidate in inventory:
        evidence = {key: value for key, value in candidate.items() if key != "candidate_id"}
        candidate_anchors[candidate["candidate_id"]] = _strings(evidence)
    owners: dict[str, set[str]] = {}
    for candidate_id, anchors in candidate_anchors.items():
        for anchor in anchors:
            owners.setdefault(anchor, set()).add(candidate_id)
    unique_anchors = {anchor for anchor, ids in owners.items() if len(ids) == 1}
    matched = {candidate_id: sorted(anchor for anchor in anchors & unique_anchors if f" {anchor} " in request_normalized) for candidate_id, anchors in candidate_anchors.items()}
    supported = [candidate["candidate_id"] for candidate in inventory if matched[candidate["candidate_id"]]]
    gate_only = {"action": "report" if supported else "abstain", "selected_candidate_ids": supported, "rationale": "Deterministic distinguishing-anchor support." if supported else "No distinguishing request-to-candidate anchor."}
    if selection["action"] == "rejected":
        gated, reason = copy.deepcopy(selection), "preserved_rejection"
    elif selection["action"] == "abstain":
        gated, reason = copy.deepcopy(selection), "preserved_model_abstention"
    else:
        retained = [candidate["candidate_id"] for candidate in inventory if candidate["candidate_id"] in selection["selected_candidate_ids"] and candidate["candidate_id"] in supported]
        gated = {"action": "report" if retained else "abstain", "selected_candidate_ids": retained, "rationale": "Retained only model-selected candidates with distinguishing request evidence." if retained else "Model selections lacked distinguishing request evidence."}
        reason = "validated_selection" if retained == selection["selected_candidate_ids"] else "filtered_supported_selection" if retained else "unsupported_selection_abstained"
    diagnostics = {"gate_version": GATE_VERSION, "gate_spec_sha256": GATE_SPEC_SHA256, "supported_candidate_ids": supported, "matched_distinguishing_anchors": matched, "reason": reason, "candidate_addition_performed": False, "removed_candidate_ids": [item for item in selection["selected_candidate_ids"] if item not in gated["selected_candidate_ids"]], "oracle_access": False}
    return gated, gate_only, diagnostics


def _load_package(package_dir: str | Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    package = Path(package_dir); manifest = json.loads((package / PACKAGE_MANIFEST).read_text(encoding="utf-8"))
    embedded_spec_hash = hashlib.sha256(json.dumps(manifest.get("gate_spec"), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if manifest.get("package_id") != PACKAGE_ID or manifest.get("pipeline_version") != PIPELINE_VERSION or manifest.get("gate_spec_sha256") != GATE_SPEC_SHA256 or embedded_spec_hash != GATE_SPEC_SHA256:
        raise ValueError("Unsupported v2.3 package identity")
    input_path, design_path = package / manifest["model_input_file"], package / manifest["oracle_free_design_file"]
    if _sha256(input_path) != manifest["model_input_sha256"] or _sha256(design_path) != manifest["oracle_free_design_sha256"]:
        raise ValueError("Oracle-free v2.3 package hash mismatch")
    inputs, designs = _read_jsonl(input_path), _read_jsonl(design_path)
    if len(inputs) != manifest["scenario_count"] or any(_nested_keys(row) & _FORBIDDEN for row in [*inputs, *designs]):
        raise ValueError("Invalid or oracle-bearing v2.3 package")
    return inputs, {row["configuration_id"]: row for row in designs}, manifest


def _read_existing(path: Path, model: str, manifest: dict[str, Any], num_ctx: int, seed: int | None = None, max_tokens: int | None = None) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = _read_jsonl(path)
    if len(rows) != len({row.get("scenario_id") for row in rows}):
        raise ValueError("Duplicate v2.3 prediction records")
    for row in rows:
        if row.get("pipeline_version") != PIPELINE_VERSION or row.get("prompt_version") != PROMPT_VERSION or row.get("model") != model or row.get("package_id") != PACKAGE_ID or row.get("num_ctx") != num_ctx or row.get("model_input_sha256") != manifest["model_input_sha256"] or row.get("oracle_free_design_sha256") != manifest["oracle_free_design_sha256"] or row.get("gate_spec_sha256") != GATE_SPEC_SHA256 or row.get("llm_call_count") != 1 or row.get("oracle_file_read") is not False or (seed is not None and row.get("seed") != seed) or (max_tokens is not None and row.get("max_tokens") != max_tokens):
            raise ValueError("Existing v2.3 prediction provenance mismatch")
    return {row["scenario_id"]: row for row in rows}


def run_gate_predictions(model: str = "qwen2.5:7b", package_dir: str | Path = DEFAULT_PACKAGE, output_dir: str | Path = DEFAULT_PREDICTIONS, base_url: str = "http://localhost:11434", timeout: float = 900.0, seed: int = 2309, max_tokens: int = 300, num_ctx: int = 8192, client: OllamaClient | None = None) -> dict[str, Any]:
    if num_ctx <= max_tokens:
        raise ValueError("num_ctx must exceed max_tokens")
    inputs, designs, package_manifest = _load_package(package_dir); output = Path(output_dir); record_path = output / PREDICTION_FILE
    runtime = client or OllamaClient(base_url, timeout); runtime.ensure_models([model])
    existing = _read_existing(record_path, model, package_manifest, num_ctx, seed, max_tokens); allowed = {row["scenario_id"] for row in inputs}
    if set(existing) - allowed:
        raise ValueError("Existing v2.3 predictions contain an unknown scenario")
    completed = len(existing); print(f"[intent-gate] oracle-free model={model} records={completed}/{len(inputs)}; remaining={len(inputs) - completed}", flush=True)
    for index, row in enumerate(inputs, start=1):
        if row["scenario_id"] in existing:
            continue
        design = designs[row["configuration_id"]]; scenario = {"scenario_id": row["scenario_id"], "before_design": design["before_design"], "after_design": design["after_design"], "change_inventory": row["change_inventory"], "engineering_change_request": row["engineering_change_request"]}
        prompt = build_topology_prompt(row, "local_graph_delta"); started = time.perf_counter_ns()
        response = runtime.chat(model, SYSTEM_PROMPT, prompt, seed=seed, max_tokens=max_tokens, response_schema=RESPONSE_SCHEMA, num_ctx=num_ctx)
        llm_ms = (time.perf_counter_ns() - started) / 1_000_000; raw, parse_diagnostics = parse_intent_response(response.content, scenario)
        gate_started = time.perf_counter_ns()
        gated, gate_only, gate_diagnostics = apply_evidence_gate(row["engineering_change_request"]["text"], row["change_inventory"], raw)
        gate_ms = (time.perf_counter_ns() - gate_started) / 1_000_000
        selections = {"ungated_llm": raw, "evidence_gate": gated, "gate_only": gate_only}
        graph_results = {mode: _graph_result(scenario["before_design"], scenario["after_design"], scenario["change_inventory"], selection["selected_candidate_ids"] if selection["action"] == "report" else [], row["engineering_change_request"]["max_depth"]) for mode, selection in selections.items()}
        record = {"scenario_id": row["scenario_id"], "configuration_id": row["configuration_id"], "model": model, "pipeline_version": PIPELINE_VERSION, "prompt_version": PROMPT_VERSION, "gate_version": GATE_VERSION, "gate_spec_sha256": GATE_SPEC_SHA256, "seed": seed, "max_tokens": max_tokens, "num_ctx": num_ctx, "package_id": PACKAGE_ID, "model_input_sha256": package_manifest["model_input_sha256"], "oracle_free_design_sha256": package_manifest["oracle_free_design_sha256"], "llm_call_count": 1, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "selections": selections, "graph_results": graph_results, "parse_diagnostics": parse_diagnostics, "gate_diagnostics": gate_diagnostics, "raw_response": response.content, "ollama_metadata": response.metadata, "timing_ms": {"llm_wall": llm_ms, "gate_wall": gate_ms}, "oracle_file_read": False, "production_modification_performed": False}
        record_path.parent.mkdir(parents=True, exist_ok=True)
        with record_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        existing[row["scenario_id"]] = record; completed += 1
        print(f"[intent-gate] completed {completed}/{len(inputs)} raw={raw['action']}:{len(raw['selected_candidate_ids'])} gated={gated['action']}:{len(gated['selected_candidate_ids'])}; remaining={len(inputs) - completed}", flush=True)
    manifest = {"prediction_id": f"{PACKAGE_ID}-{intent_mode_for_model(model).upper()}-PREDICTIONS-2.3", "pipeline_version": PIPELINE_VERSION, "prompt_version": PROMPT_VERSION, "gate_version": GATE_VERSION, "gate_spec_sha256": GATE_SPEC_SHA256, "package_id": PACKAGE_ID, "model_input_file": package_manifest["model_input_file"], "model_input_sha256": package_manifest["model_input_sha256"], "oracle_free_design_sha256": package_manifest["oracle_free_design_sha256"], "prediction_file": PREDICTION_FILE, "prediction_sha256": _sha256(record_path), "scenario_count": len(inputs), "model": model, "seed": seed, "temperature": 0, "max_tokens": max_tokens, "num_ctx": num_ctx, "llm_call_count": completed, "derived_gate_only_llm_call_count": 0, "oracle_file_read": False, "metrics_generated": False, "prediction_complete": completed == len(inputs), "posthoc_tuning_allowed": False}
    output.mkdir(parents=True, exist_ok=True); (output / PREDICTION_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _median(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [row[key] for row in rows if row.get(key) is not None]
    return round(statistics.median(values), 6) if values else None


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"scenarios": len(rows)}
    for prefix in ("candidate", "root", "impact", "path"):
        tp, fp, fn = sum(row[f"{prefix}_tp"] for row in rows), sum(row[f"{prefix}_fp"] for row in rows), sum(row[f"{prefix}_fn"] for row in rows)
        precision, recall = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
        result.update({f"{prefix}_precision": round(precision, 6), f"{prefix}_recall": round(recall, 6), f"{prefix}_f1": round(2 * precision * recall / (precision + recall) if precision + recall else 0.0, 6), f"{prefix}_exact_accuracy": round(sum(row[f"{prefix}_exact"] for row in rows) / len(rows), 6)})
    negatives = [row for row in rows if row["expected_action"] == "abstain"]
    result.update({"action_accuracy": round(sum(row["action_correct"] for row in rows) / len(rows), 6), "rejected_output_rate": round(sum(row["rejected_output"] for row in rows) / len(rows), 6), "false_positive_scenario_rate": round(sum(row["candidate_fp"] > 0 for row in rows) / len(rows), 6), "distractor_rejection_rate": round(1 - sum(row["candidate_fp"] for row in rows) / sum(row["distractor_total"] for row in rows), 6), "unwarranted_report_rate": round(sum(row["predicted_action"] == "report" for row in negatives) / len(negatives), 6) if negatives else None, "gate_intervention_rate": round(sum(row["gate_intervened"] for row in rows) / len(rows), 6), "removed_candidate_count": sum(row["removed_candidate_count"] for row in rows), "median_prompt_tokens": _median(rows, "prompt_tokens"), "median_llm_wall_seconds": _median(rows, "llm_wall_seconds"), "median_gate_wall_seconds": _median(rows, "gate_wall_seconds")})
    return result


def score_gate_predictions(package_dir: str | Path = DEFAULT_PACKAGE, prediction_dir: str | Path = DEFAULT_PREDICTIONS, output_dir: str | Path = DEFAULT_SCORES) -> dict[str, Any]:
    package, predictions = Path(package_dir), Path(prediction_dir); pm = json.loads((predictions / PREDICTION_MANIFEST).read_text(encoding="utf-8"))
    inputs, _, manifest = _load_package(package); oracle_path = package / manifest["oracle_file"]
    if _sha256(oracle_path) != manifest["oracle_sha256"]:
        raise ValueError("v2.3 oracle hash mismatch")
    prediction_path = predictions / pm["prediction_file"]; prediction_hash = _sha256(prediction_path)
    if pm.get("prediction_sha256") != prediction_hash or pm.get("pipeline_version") != PIPELINE_VERSION or pm.get("prompt_version") != PROMPT_VERSION or pm.get("gate_version") != GATE_VERSION or pm.get("gate_spec_sha256") != GATE_SPEC_SHA256 or pm.get("package_id") != PACKAGE_ID or pm.get("model_input_sha256") != manifest["model_input_sha256"] or pm.get("oracle_free_design_sha256") != manifest["oracle_free_design_sha256"] or pm.get("scenario_count") != manifest["scenario_count"] or pm.get("llm_call_count") != manifest["scenario_count"] or pm.get("oracle_file_read") is not False or pm.get("metrics_generated") is not False or not pm.get("prediction_complete"):
        raise ValueError("Frozen v2.3 prediction identity or hash mismatch")
    records = _read_existing(prediction_path, pm["model"], manifest, pm["num_ctx"], pm["seed"], pm["max_tokens"]); oracles = {row["scenario_id"]: row for row in _read_jsonl(oracle_path)}; expected_ids = {row["scenario_id"] for row in inputs}
    if set(records) != expected_ids or set(oracles) != expected_ids:
        raise ValueError("v2.3 scenario identity mismatch")
    rows: list[dict[str, Any]] = []
    for scenario_id in sorted(expected_ids):
        record, oracle = records[scenario_id], oracles[scenario_id]
        for mode in MODES:
            selection, graph = record["selections"][mode], record["graph_results"][mode]
            predicted = selection["selected_candidate_ids"] if selection["action"] == "report" else []
            metrics = {"candidate": _set_metrics(oracle["intended_candidate_ids"], predicted), "root": _set_metrics(oracle["root_node_ids"], graph["root_node_ids"]), "impact": _set_metrics(oracle["affected_node_ids"], graph["affected_node_ids"]), "path": _set_metrics(_path_keys(oracle["impact_paths"]), _path_keys(graph["impact_paths"]))}
            raw_ids = record["selections"]["ungated_llm"]["selected_candidate_ids"]
            raw_selection = record["selections"]["ungated_llm"]
            intervened = selection["action"] != raw_selection["action"] or selection["selected_candidate_ids"] != raw_selection["selected_candidate_ids"]
            row: dict[str, Any] = {"mode": mode, "scenario_id": scenario_id, "intent_case_type": oracle["intent_case_type"], "expected_action": oracle["expected_action"], "predicted_action": selection["action"], "expected_ids": oracle["intended_candidate_ids"], "predicted_ids": predicted, "distractor_total": 4 - len(set(oracle["intended_candidate_ids"])), "action_correct": selection["action"] == oracle["expected_action"], "rejected_output": selection["action"] == "rejected", "gate_intervened": mode == "evidence_gate" and intervened, "removed_candidate_count": len(set(raw_ids) - set(predicted)) if mode == "evidence_gate" else 0, "prompt_tokens": None if mode == "gate_only" else record["ollama_metadata"].get("prompt_eval_count"), "llm_wall_seconds": None if mode == "gate_only" else record["timing_ms"]["llm_wall"] / 1000, "gate_wall_seconds": None if mode == "ungated_llm" else record["timing_ms"]["gate_wall"] / 1000}
            for prefix, values in metrics.items():
                row.update({f"{prefix}_{key}": value for key, value in values.items()})
            rows.append(row)
    by_mode = {mode: _aggregate([row for row in rows if row["mode"] == mode]) for mode in MODES}
    for mode in MODES:
        by_mode[mode]["llm_call_count"] = 0 if mode == "gate_only" else len(expected_ids)
        by_mode[mode]["additional_gate_llm_call_count"] = 0
    by_case = {mode: {case: _aggregate([row for row in rows if row["mode"] == mode and row["intent_case_type"] == case]) for case in CASE_TYPES} for mode in MODES}
    aggregate = {"evaluation_id": f"{PACKAGE_ID}-{intent_mode_for_model(pm['model']).upper()}-SCORE-2.3", "pipeline_version": PIPELINE_VERSION, "model": pm["model"], "scenario_count": len(expected_ids), "gate_spec_sha256": GATE_SPEC_SHA256, "modes": by_mode, "by_case_type": by_case}
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True); (output / "evaluation_metrics.json").write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
    table = [{"mode": mode, **by_mode[mode]} for mode in MODES]
    with (output / "evaluation_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    flat = [{**row, "expected_ids": "|".join(row["expected_ids"]), "predicted_ids": "|".join(row["predicted_ids"])} for row in rows]
    with (output / "scenario_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    score_manifest = {"evaluation_id": aggregate["evaluation_id"], "pipeline_version": PIPELINE_VERSION, "package_id": PACKAGE_ID, "gate_version": GATE_VERSION, "gate_spec_sha256": GATE_SPEC_SHA256, "model_input_sha256": manifest["model_input_sha256"], "oracle_free_design_sha256": manifest["oracle_free_design_sha256"], "oracle_sha256": manifest["oracle_sha256"], "prediction_sha256": prediction_hash, "prediction_file_unchanged_during_scoring": _sha256(prediction_path) == prediction_hash, "inference_and_scoring_processes_separate": True, "oracle_loaded_only_by_scoring_command": True, "oracle_correction_performed": False, "posthoc_tuning_allowed": False}
    (output / "evaluation_manifest.json").write_text(json.dumps(score_manifest, indent=2) + "\n", encoding="utf-8")
    return aggregate
