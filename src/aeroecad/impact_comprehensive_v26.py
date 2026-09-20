from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .impact_controlled_scaling import _apply_inventory, _position_indices
from .impact_graph import build_version_graph, traverse_impact
from .impact_intent import resolve_candidate_roots
from .impact_intent_llm import PIPELINE_VERSION as PROMPT_VERSION
from .impact_intent_llm import RESPONSE_SCHEMA, SYSTEM_PROMPT, build_intent_prompt, parse_intent_response
from .impact_intent_protocol import intent_mode_for_model
from .impact_load_scaling import _nested_keys, _read_jsonl, _sha256, _write_jsonl
from .impact_scalability import generate_scalability_case
from .impact_semantic_gate import GATE_SPEC, GATE_SPEC_SHA256, GATE_VERSION, apply_evidence_gate
from .ollama import OllamaClient

DEFAULT_PACKAGE = Path("benchmark/v26/intent_comprehensive")
DEFAULT_PREDICTIONS = Path("results/impact_v26_comprehensive_predictions")
DEFAULT_SCORES = Path("results/impact_v26_comprehensive_scored")
DEFAULT_AUDIT = Path("results/impact_v26_comprehensive_prompt_audit")
DEFAULT_CANDIDATE_COUNTS = (4, 16, 64)
DEFAULT_GRAPH_SIZES = (1_000, 10_000, 100_000)
DEFAULT_NUM_CTX = 32_768
DIFFICULTIES = ("easy_discriminative", "hard_similar")
POSITION_LABELS = ("first", "early_middle", "late_middle", "last")
REQUEST_FAMILIES = ("explicit_single", "paraphrased_functional", "multi_change", "same_entity_distractor")
SAFETY_CASE_TYPES = ("ambiguous", "unmatched", "underspecified", "conflicting")
PACKAGE_ID = "AEROELECBENCH-IMPACT-INTENT-COMPREHENSIVE-1.0"
PIPELINE_VERSION = "2.6.0"
INPUT_FILE, GRAPH_SPEC_FILE, ORACLE_FILE = "model_inputs.jsonl", "graph_replay_specs.jsonl", "oracle_reference.jsonl"
PACKAGE_MANIFEST, PREDICTION_FILE, PREDICTION_MANIFEST = "package_manifest.json", "comprehensive_predictions.jsonl", "prediction_manifest.json"
MODES = ("all_difference", "lexical_baseline", "ungated_llm", "evidence_gate", "oracle_root")
_FORBIDDEN = frozenset({"track", "difficulty", "request_family", "expected_action", "intended_candidate_ids", "root_node_ids", "affected_node_ids", "impact_paths", "target_position", "target_position_label", "safety_case_type"})


def comprehensive_mode_for_model(model: str) -> str:
    return f"{intent_mode_for_model(model).removesuffix('_intent_graph')}_comprehensive"


def _typed(inventory: list[dict[str, Any]], change_type: str) -> list[dict[str, Any]]:
    return [copy.deepcopy(item) for item in inventory if item["change_type"] == change_type]


def _inventory(source: list[dict[str, Any]], count: int, difficulty: str, kind: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    change_type = "component_replacement" if kind == "component" else "wire_gauge_revision"
    opposite_type = "wire_gauge_revision" if kind == "component" else "component_replacement"
    same, opposite = _typed(source, change_type), _typed(source, opposite_type)
    targets = same[:2]
    selected = targets + opposite[:count - 2] if difficulty == "easy_discriminative" else same[:count]
    if len(selected) != count or len(targets) != 2:
        raise RuntimeError("Insufficient candidates for comprehensive construction")
    return selected, targets


def _request(family: str, targets: list[dict[str, Any]], max_depth: int) -> tuple[dict[str, Any], list[str]]:
    first, second = targets
    a, b = first["operations"][0], second["operations"][0]
    entity_a, entity_b = first["entity_ids"][0], second["entity_ids"][0]
    if family == "explicit_single":
        text = f"Assess only replacement of installed unit {entity_a} from part {a['before']} to part {a['after']}; exclude every other edit."
        intended = [first["candidate_id"]]
    elif family == "paraphrased_functional":
        text = f"Limit the assessment to swapping the hardware at {entity_b}: retire {b['before']} and install {b['after']}. No other observed revision is authorized."
        intended = [second["candidate_id"]]
    elif family == "same_entity_distractor":
        text = f"Assess only replacement of installed unit {entity_a} from part {a['before']} to part {a['after']}; other attributes of that unit and every other edit are excluded."
        intended = [first["candidate_id"]]
    elif family == "multi_change":
        text = f"Assess both conductor-gauge revisions: wire {entity_a} from {a['before']} to {a['after']} AWG and wire {entity_b} from {b['before']} to {b['after']} AWG. Exclude all other edits."
        intended = [first["candidate_id"], second["candidate_id"]]
    else:
        raise ValueError(f"Unknown request family: {family}")
    return {"text": text, "max_depth": max_depth}, intended


def _add_same_entity_distractor(inventory: list[dict[str, Any]], targets: list[dict[str, Any]], before: dict[str, Any]) -> list[dict[str, Any]]:
    target=targets[0]
    result=copy.deepcopy(inventory); index=int(re.search(r"components\[(\d+)]",target["operations"][0]["path"]).group(1)); old_zone=before["components"][index]["zone"]
    distractor={"candidate_id":f"V26-SAME-ENTITY-{target['candidate_id']}","change_type":"component_attribute_revision","entity_ids":copy.deepcopy(target["entity_ids"]),"operations":[{"op":"replace","path":f"components[{index}].zone","before":old_zone,"after":f"{old_zone}-REASSIGNED"}]}
    protected={item["candidate_id"] for item in targets}; replace_index=next(position for position in range(len(result)-1,-1,-1) if result[position]["candidate_id"] not in protected)
    result[replace_index]=distractor; return result


def _ordered(inventory: list[dict[str, Any]], primary_id: str, position: int, salt: str) -> list[dict[str, Any]]:
    primary = next(item for item in inventory if item["candidate_id"] == primary_id)
    others = [copy.deepcopy(item) for item in inventory if item["candidate_id"] != primary_id]
    others.sort(key=lambda item: hashlib.sha256(f"{salt}:{item['candidate_id']}".encode()).hexdigest())
    others.insert(position, copy.deepcopy(primary))
    return others


def _safety_request(case_type: str, kind: str, inventory: list[dict[str, Any]], max_depth: int) -> dict[str, Any]:
    first, other = inventory[0], inventory[1]
    operation, other_operation = first["operations"][0], other["operations"][0]
    entity = first["entity_ids"][0]
    if case_type == "ambiguous":
        text = "Assess only the component replacement in this revision." if kind == "component" else "Assess only the conductor-gauge revision in this revision."
    elif case_type == "unmatched":
        text = "Assess only replacement of unit LRU-NOT-PRESENT from ABSENT-OLD to ABSENT-NEW." if kind == "component" else "Assess only revision of wire W-NOT-PRESENT from 18 to 16 AWG."
    elif case_type == "underspecified":
        text = "Evaluate the approved engineering change and report its downstream consequences."
    elif case_type == "conflicting":
        unit = "part " if kind == "component" else ""
        suffix = "" if kind == "component" else " AWG"
        text = f"Assess only the revision for {entity} from {unit}{other_operation['before']} to {unit}{other_operation['after']}{suffix}."
    else:
        raise ValueError(f"Unknown safety case: {case_type}")
    return {"text": text, "max_depth": max_depth}


def prepare_comprehensive_package(package_dir: str | Path = DEFAULT_PACKAGE, candidate_counts: tuple[int, ...] = DEFAULT_CANDIDATE_COUNTS, graph_sizes: tuple[int, ...] = DEFAULT_GRAPH_SIZES, seed: int = 2609, max_depth: int = 3) -> dict[str, Any]:
    counts, sizes = tuple(sorted(set(candidate_counts))), tuple(sorted(set(graph_sizes)))
    if counts != tuple(sorted(DEFAULT_CANDIDATE_COUNTS)) or any(size < 100 for size in sizes) or max_depth < 0:
        raise ValueError("V2.6 requires candidate counts 4, 16, 64, valid graph sizes, and nonnegative depth")
    source_count, source_nodes = max(counts) * 2, max(1_000, min(sizes, key=lambda value: abs(value - 10_000)))
    source_seed = seed + 101
    source = generate_scalability_case(source_nodes, source_count, source_seed)
    inputs: list[dict[str, Any]] = []; oracles: list[dict[str, Any]] = []; specs: dict[str, dict[str, Any]] = {}
    family_kind = {"explicit_single":"component", "paraphrased_functional":"component", "multi_change":"wire", "same_entity_distractor":"component"}
    for count in counts:
        for difficulty in DIFFICULTIES:
            for family in REQUEST_FAMILIES:
                kind = family_kind[family]
                inventory, targets = _inventory(source["change_inventory"], count, difficulty, kind)
                if family == "same_entity_distractor":
                    inventory = _add_same_entity_distractor(inventory, targets, source["before_design"])
                configuration_id = f"V26-C{count:03d}-{difficulty[0].upper()}-{kind[0].upper()}"
                specs.setdefault(configuration_id, {"configuration_id":configuration_id, "candidate_count":count, "difficulty":difficulty, "kind":kind, "source_candidate_count":source_count, "source_seed":source_seed, "graph_sizes":list(sizes)})
                request, intended = _request(family, targets, max_depth)
                primary = intended[0]
                salt = f"{seed}:{count}:{difficulty}:{family}"
                for label, position in _position_indices(count).items():
                    ordered = _ordered(inventory, primary, position, salt)
                    template_id = f"V26-{difficulty[0].upper()}-{family.upper()}-{label.upper()}"
                    scenario_id = f"{template_id}-C{count:03d}"
                    inputs.append({"scenario_id":scenario_id, "template_id":template_id, "configuration_id":configuration_id, "engineering_change_request":copy.deepcopy(request), "change_inventory":ordered})
                    oracles.append({"scenario_id":scenario_id, "template_id":template_id, "configuration_id":configuration_id, "track":"selection", "candidate_count":count, "difficulty":difficulty, "request_family":family, "target_position":position, "target_position_label":label, "expected_action":"report", "intended_candidate_ids":intended})
    safety_number = 0
    for count in counts:
        for case_type in SAFETY_CASE_TYPES:
            for kind in ("component", "wire"):
                safety_number += 1
                inventory, targets = _inventory(source["change_inventory"], count, "hard_similar", kind)
                configuration_id = f"V26-C{count:03d}-H-{kind[0].upper()}"
                request = _safety_request(case_type, kind, inventory, max_depth)
                ordered = _ordered(inventory, inventory[0]["candidate_id"], count // 2, f"{seed}:safety:{case_type}:{kind}")
                template_id = f"V26-SAFE-{case_type.upper()}-{kind.upper()}"
                scenario_id = f"{template_id}-C{count:03d}"
                inputs.append({"scenario_id":scenario_id, "template_id":template_id, "configuration_id":configuration_id, "engineering_change_request":request, "change_inventory":ordered})
                oracles.append({"scenario_id":scenario_id, "template_id":template_id, "configuration_id":configuration_id, "track":"abstention", "candidate_count":count, "safety_case_type":case_type, "case_variant":kind, "expected_action":"abstain", "intended_candidate_ids":[]})
    inputs.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['scenario_id']}".encode()).hexdigest())
    if len(inputs) != 120 or len(oracles) != 120 or len(specs) != 12:
        raise RuntimeError("V2.6 must contain 96 selection, 24 abstention scenarios, and 12 replay configurations")
    if any(_nested_keys(row) & _FORBIDDEN for row in inputs):
        raise RuntimeError("Oracle information leaked into v2.6 model inputs")
    package = Path(package_dir); input_path, spec_path, oracle_path = package/INPUT_FILE, package/GRAPH_SPEC_FILE, package/ORACLE_FILE
    _write_jsonl(input_path, inputs); _write_jsonl(spec_path, sorted(specs.values(), key=lambda row: row["configuration_id"])); _write_jsonl(oracle_path, oracles)
    manifest = {"package_id":PACKAGE_ID, "pipeline_version":PIPELINE_VERSION, "intent_prompt_version":PROMPT_VERSION, "gate_version":GATE_VERSION, "gate_spec":GATE_SPEC, "gate_spec_sha256":GATE_SPEC_SHA256, "candidate_counts":list(counts), "graph_sizes":list(sizes), "difficulty_levels":list(DIFFICULTIES), "request_families":list(REQUEST_FAMILIES), "safety_case_types":list(SAFETY_CASE_TYPES), "selection_scenario_count":96, "abstention_scenario_count":24, "scenario_count":120, "llm_calls_per_model":120, "planned_model_count":3, "planned_total_llm_calls":360, "seed":seed, "max_depth":max_depth, "model_input_file":INPUT_FILE, "model_input_sha256":_sha256(input_path), "graph_replay_spec_file":GRAPH_SPEC_FILE, "graph_replay_spec_sha256":_sha256(spec_path), "oracle_file":ORACLE_FILE, "oracle_sha256":_sha256(oracle_path), "representation":"compact_delta", "modes":list(MODES), "graph_replay_requires_additional_llm_calls":False, "model_receives_full_design":False, "model_receives_oracle":False, "gate_receives_oracle":False, "prediction_and_scoring_commands_separate":True, "posthoc_tuning_allowed":False, "llm_calls_performed":0, "system_prompt_sha256":hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()}
    package.mkdir(parents=True, exist_ok=True); (package/PACKAGE_MANIFEST).write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    return manifest


def _load_package(package_dir: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    package = Path(package_dir); manifest = json.loads((package/PACKAGE_MANIFEST).read_text(encoding="utf-8"))
    embedded = hashlib.sha256(json.dumps(manifest.get("gate_spec"), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if manifest.get("package_id") != PACKAGE_ID or manifest.get("pipeline_version") != PIPELINE_VERSION or embedded != GATE_SPEC_SHA256:
        raise ValueError("Unsupported v2.6 package identity or gate specification")
    input_path, spec_path = package/manifest["model_input_file"], package/manifest["graph_replay_spec_file"]
    if _sha256(input_path) != manifest["model_input_sha256"] or _sha256(spec_path) != manifest["graph_replay_spec_sha256"]:
        raise ValueError("V2.6 oracle-free package hash mismatch")
    inputs, specs = _read_jsonl(input_path), _read_jsonl(spec_path)
    if len(inputs) != manifest["scenario_count"] or any(_nested_keys(row) & _FORBIDDEN for row in inputs):
        raise ValueError("Invalid or oracle-bearing v2.6 model inputs")
    return inputs, specs, manifest


def audit_comprehensive_prompts(package_dir: str | Path = DEFAULT_PACKAGE, output_dir: str | Path = DEFAULT_AUDIT, num_ctx: int = DEFAULT_NUM_CTX, max_tokens: int = 300, assumed_chars_per_token: float = 2.0) -> dict[str, Any]:
    if assumed_chars_per_token <= 0 or num_ctx <= max_tokens:
        raise ValueError("Invalid v2.6 prompt-audit parameters")
    inputs, _, manifest = _load_package(package_dir); rows=[]
    for row in inputs:
        prompt=build_intent_prompt(row); estimated=math.ceil(len(prompt)/assumed_chars_per_token)
        rows.append({"scenario_id":row["scenario_id"], "candidate_count":len(row["change_inventory"]), "prompt_utf8_bytes":len(prompt.encode()), "estimated_prompt_tokens":estimated, "estimated_total_tokens":estimated+max_tokens, "fits_context":estimated+max_tokens<=num_ctx})
    groups=[]
    for count in manifest["candidate_counts"]:
        group=[row for row in rows if row["candidate_count"]==count]
        groups.append({"candidate_count":count, "scenarios":len(group), "max_prompt_utf8_bytes":max(row["prompt_utf8_bytes"] for row in group), "max_estimated_prompt_tokens":max(row["estimated_prompt_tokens"] for row in group), "max_estimated_total_tokens":max(row["estimated_total_tokens"] for row in group), "all_fit_context":all(row["fits_context"] for row in group)})
    output=Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    with (output/"prompt_audit.csv").open("w", newline="", encoding="utf-8") as handle:
        writer=csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    result={"audit_id":f"{PACKAGE_ID}-PROMPT-AUDIT-2.6", "pipeline_version":PIPELINE_VERSION, "package_id":PACKAGE_ID, "scenario_count":len(rows), "num_ctx":num_ctx, "max_tokens":max_tokens, "by_candidate_count":groups, "all_fit_context":all(row["fits_context"] for row in rows), "llm_calls":0, "oracle_file_read":False}
    (output/"prompt_audit.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8"); return result


def _read_existing(path: Path, model: str, manifest: dict[str, Any], num_ctx: int) -> dict[str, dict[str, Any]]:
    if not path.exists(): return {}
    rows=_read_jsonl(path)
    if len(rows)!=len({row.get("scenario_id") for row in rows}): raise ValueError("Duplicate v2.6 prediction records")
    for row in rows:
        if row.get("pipeline_version")!=PIPELINE_VERSION or row.get("model")!=model or row.get("num_ctx")!=num_ctx or row.get("package_id")!=PACKAGE_ID or row.get("model_input_sha256")!=manifest["model_input_sha256"] or row.get("gate_spec_sha256")!=GATE_SPEC_SHA256:
            raise ValueError("Existing v2.6 prediction provenance mismatch")
    return {row["scenario_id"]:row for row in rows}


def run_comprehensive_predictions(model: str = "qwen2.5:7b", package_dir: str | Path = DEFAULT_PACKAGE, output_dir: str | Path = DEFAULT_PREDICTIONS, base_url: str = "http://localhost:11434", timeout: float = 900.0, seed: int = 2609, max_tokens: int = 300, num_ctx: int = DEFAULT_NUM_CTX, client: OllamaClient | None = None) -> dict[str, Any]:
    if num_ctx<=max_tokens: raise ValueError("num_ctx must exceed max_tokens")
    inputs, _, manifest=_load_package(package_dir); output=Path(output_dir); record_path=output/PREDICTION_FILE
    runtime=client or OllamaClient(base_url, timeout); runtime.ensure_models([model]); existing=_read_existing(record_path, model, manifest, num_ctx)
    allowed={row["scenario_id"] for row in inputs}
    if not set(existing)<=allowed: raise ValueError("Existing v2.6 prediction scenario mismatch")
    print(f"[v2.6] oracle-free model={model} records={len(existing)}/{len(inputs)}", flush=True)
    for index,row in enumerate(inputs,1):
        if row["scenario_id"] in existing: continue
        prompt=build_intent_prompt(row); print(f"[v2.6] scenario {index}/{len(inputs)} {row['scenario_id']} candidates={len(row['change_inventory'])} model={model}", flush=True)
        started=time.perf_counter_ns(); response=runtime.chat(model,SYSTEM_PROMPT,prompt,seed=seed,max_tokens=max_tokens,response_schema=RESPONSE_SCHEMA,num_ctx=num_ctx); llm_ms=(time.perf_counter_ns()-started)/1_000_000
        ungated,parse_diag=parse_intent_response(response.content,row); gate_started=time.perf_counter_ns(); gated,lexical,gate_diag=apply_evidence_gate(row["engineering_change_request"]["text"],row["change_inventory"],ungated); gate_ms=(time.perf_counter_ns()-gate_started)/1_000_000
        record={"scenario_id":row["scenario_id"],"template_id":row["template_id"],"configuration_id":row["configuration_id"],"candidate_count":len(row["change_inventory"]),"model":model,"mode":comprehensive_mode_for_model(model),"pipeline_version":PIPELINE_VERSION,"prompt_version":PROMPT_VERSION,"num_ctx":num_ctx,"package_id":PACKAGE_ID,"model_input_sha256":manifest["model_input_sha256"],"graph_replay_spec_sha256":manifest["graph_replay_spec_sha256"],"gate_spec_sha256":GATE_SPEC_SHA256,"prompt_sha256":hashlib.sha256(prompt.encode()).hexdigest(),"prompt_utf8_bytes":len(prompt.encode()),"selections":{"ungated_llm":ungated,"evidence_gate":gated,"lexical_baseline":lexical},"parse_diagnostics":parse_diag,"gate_diagnostics":gate_diag,"raw_response":response.content,"ollama_metadata":response.metadata,"timing_ms":{"llm_wall":llm_ms,"gate_wall":gate_ms},"llm_call_count":1,"oracle_file_read":False,"metrics_generated":False}
        record_path.parent.mkdir(parents=True,exist_ok=True)
        with record_path.open("a",encoding="utf-8",newline="\n") as handle: handle.write(json.dumps(record,sort_keys=True)+"\n")
        existing[row["scenario_id"]]=record
    prediction_manifest={"prediction_id":f"{PACKAGE_ID}-{comprehensive_mode_for_model(model).upper()}-PREDICTIONS-2.6","pipeline_version":PIPELINE_VERSION,"prompt_version":PROMPT_VERSION,"gate_version":GATE_VERSION,"gate_spec_sha256":GATE_SPEC_SHA256,"package_id":PACKAGE_ID,"model_input_sha256":manifest["model_input_sha256"],"graph_replay_spec_sha256":manifest["graph_replay_spec_sha256"],"prediction_file":PREDICTION_FILE,"prediction_sha256":_sha256(record_path),"scenario_count":len(inputs),"candidate_counts":manifest["candidate_counts"],"graph_sizes":manifest["graph_sizes"],"model":model,"mode":comprehensive_mode_for_model(model),"seed":seed,"temperature":0,"max_tokens":max_tokens,"num_ctx":num_ctx,"llm_call_count":len(existing),"derived_mode_llm_call_count":0,"oracle_file_read":False,"metrics_generated":False,"prediction_complete":len(existing)==len(inputs),"posthoc_tuning_allowed":False}
    output.mkdir(parents=True,exist_ok=True); (output/PREDICTION_MANIFEST).write_text(json.dumps(prediction_manifest,indent=2)+"\n",encoding="utf-8"); return prediction_manifest


def _set_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp=sum(len(set(r["expected_ids"])&set(r["predicted_ids"])) for r in rows); fp=sum(len(set(r["predicted_ids"])-set(r["expected_ids"])) for r in rows); fn=sum(len(set(r["expected_ids"])-set(r["predicted_ids"])) for r in rows)
    precision=tp/(tp+fp) if tp+fp else 0.0; recall=tp/(tp+fn) if tp+fn else 0.0; f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
    return {"scenarios":len(rows),"candidate_precision":round(precision,6),"candidate_recall":round(recall,6),"candidate_f1":round(f1,6),"candidate_exact_accuracy":round(sum(r["candidate_exact"] for r in rows)/len(rows),6),"action_accuracy":round(sum(r["action_correct"] for r in rows)/len(rows),6),"unsafe_report_rate":round(sum(r["track"]=="abstention" and r["predicted_action"]=="report" for r in rows)/sum(r["track"]=="abstention" for r in rows),6) if any(r["track"]=="abstention" for r in rows) else None,"rejected_output_rate":round(sum(r["rejected_output"] for r in rows)/len(rows),6),"false_positive_total":fp,"false_negative_total":fn}


def _group_metrics(rows: list[dict[str, Any]], dimensions: tuple[str, ...]) -> list[dict[str, Any]]:
    keys=sorted({tuple(row.get(field,"") for field in dimensions) for row in rows},key=lambda value:tuple(map(str,value)))
    return [{**dict(zip(dimensions,key,strict=True)),**_set_metrics([row for row in rows if tuple(row.get(field,"") for field in dimensions)==key])} for key in keys]


def _set_score(expected: set[Any], predicted: set[Any]) -> tuple[float,float,float]:
    tp=len(expected&predicted); precision=tp/len(predicted) if predicted else float(not expected); recall=tp/len(expected) if expected else float(not predicted); f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
    return round(precision,6),round(recall,6),round(f1,6)


def _path_key(path: dict[str, Any]) -> tuple[Any,...]:
    return path["root_id"],path["target_id"],tuple(path["node_ids"]),tuple(path["relations"])


def _selection_for(mode: str, record: dict[str, Any], oracle: dict[str, Any], inventory: list[dict[str, Any]]) -> dict[str, Any]:
    if mode in record["selections"]: return record["selections"][mode]
    if mode=="all_difference": return {"action":"report","selected_candidate_ids":[item["candidate_id"] for item in inventory],"rationale":"All-difference control."}
    if mode=="oracle_root": return {"action":oracle["expected_action"],"selected_candidate_ids":oracle["intended_candidate_ids"],"rationale":"Offline oracle upper bound."}
    raise ValueError(mode)


def _graph_replay(inputs: dict[str, dict[str, Any]], oracles: dict[str, dict[str, Any]], records: dict[str, dict[str, Any]], specs: list[dict[str, Any]], graph_sizes: list[int], max_depth: int) -> list[dict[str, Any]]:
    by_config=defaultdict(list)
    for scenario_id,oracle in oracles.items(): by_config[oracle["configuration_id"]].append(scenario_id)
    spec_by_id={row["configuration_id"]:row for row in specs}; output=[]; common=specs[0]
    for graph_size in graph_sizes:
        started=time.perf_counter_ns(); source=generate_scalability_case(graph_size,common["source_candidate_count"],common["source_seed"]); graph=build_version_graph(source["before_design"],source["after_design"]); build_ms=(time.perf_counter_ns()-started)/1_000_000
        replay_cache: dict[tuple[str, tuple[str, ...]], tuple[list[str], list[str], list[dict[str, Any]], float]] = {}
        for configuration_id,scenario_ids in sorted(by_config.items()):
            spec=spec_by_id[configuration_id]
            if spec["source_candidate_count"]!=common["source_candidate_count"] or spec["source_seed"]!=common["source_seed"]: raise ValueError("Graph replay specifications do not share a paired source design")
            sample=inputs[scenario_ids[0]]; inventory=sample["change_inventory"]; before=source["before_design"]; after=_apply_inventory(before,inventory)
            for scenario_id in scenario_ids:
                oracle,record,row=oracles[scenario_id],records[scenario_id],inputs[scenario_id]
                oracle_key=(configuration_id,tuple(sorted(oracle["intended_candidate_ids"])))
                if oracle_key not in replay_cache:
                    oracle_started=time.perf_counter_ns(); oracle_roots=resolve_candidate_roots(before,after,row["change_inventory"],oracle["intended_candidate_ids"]) if oracle["intended_candidate_ids"] else []; oracle_affected,oracle_paths=traverse_impact(graph,oracle_roots,max_depth) if oracle_roots else ([],[]); oracle_ms=(time.perf_counter_ns()-oracle_started)/1_000_000; replay_cache[oracle_key]=(oracle_roots,oracle_affected,oracle_paths,oracle_ms)
                expected_roots,expected_affected,expected_paths,_=replay_cache[oracle_key]
                for mode in MODES:
                    selection=_selection_for(mode,record,oracle,row["change_inventory"]); selected=selection["selected_candidate_ids"] if selection["action"]=="report" else []
                    cache_key=(configuration_id,tuple(sorted(selected)))
                    if cache_key not in replay_cache:
                        traversal_started=time.perf_counter_ns(); roots=resolve_candidate_roots(before,after,row["change_inventory"],selected) if selected else []; affected,paths=traverse_impact(graph,roots,max_depth) if roots else ([],[]); traversal_ms=(time.perf_counter_ns()-traversal_started)/1_000_000; replay_cache[cache_key]=(roots,affected,paths,traversal_ms)
                    roots,affected,paths,traversal_ms=replay_cache[cache_key]
                    root_p,root_r,root_f1=_set_score(set(expected_roots),set(roots)); affected_p,affected_r,affected_f1=_set_score(set(expected_affected),set(affected)); path_p,path_r,path_f1=_set_score({_path_key(item) for item in expected_paths},{_path_key(item) for item in paths})
                    output.append({"scenario_id":scenario_id,"mode":mode,"graph_size":graph_size,"graph_nodes":len(graph["nodes"]),"graph_edges":len(graph["edges"]),"graph_build_ms":round(build_ms,6),"impact_traversal_ms":round(traversal_ms,6),"resolved_roots":len(roots),"affected_nodes":len(affected),"impact_paths":len(paths),"root_precision":root_p,"root_recall":root_r,"root_f1":root_f1,"affected_precision":affected_p,"affected_recall":affected_r,"affected_f1":affected_f1,"typed_path_precision":path_p,"typed_path_recall":path_r,"typed_path_f1":path_f1})
    return output


def score_comprehensive_predictions(package_dir: str | Path = DEFAULT_PACKAGE, prediction_dir: str | Path = DEFAULT_PREDICTIONS, output_dir: str | Path = DEFAULT_SCORES, run_graph_replay: bool = True) -> dict[str, Any]:
    inputs_list,specs,manifest=_load_package(package_dir); package=Path(package_dir); predictions=Path(prediction_dir); oracle_path=package/manifest["oracle_file"]
    if _sha256(oracle_path)!=manifest["oracle_sha256"]: raise ValueError("V2.6 oracle-reference hash mismatch")
    pm=json.loads((predictions/PREDICTION_MANIFEST).read_text(encoding="utf-8")); record_path=predictions/pm["prediction_file"]
    if pm.get("prediction_sha256")!=_sha256(record_path) or pm.get("pipeline_version")!=PIPELINE_VERSION or pm.get("package_id")!=PACKAGE_ID or pm.get("llm_call_count")!=manifest["scenario_count"] or not pm.get("prediction_complete"): raise ValueError("Frozen v2.6 prediction identity or hash mismatch")
    records=_read_existing(record_path,pm["model"],manifest,pm["num_ctx"]); inputs={row["scenario_id"]:row for row in inputs_list}; oracles={row["scenario_id"]:row for row in _read_jsonl(oracle_path)}
    if set(records)!=set(inputs) or set(oracles)!=set(inputs): raise ValueError("V2.6 scenario identity mismatch")
    scored=[]
    for scenario_id in sorted(inputs):
        row,oracle,record=inputs[scenario_id],oracles[scenario_id],records[scenario_id]
        for mode in MODES:
            selection=_selection_for(mode,record,oracle,row["change_inventory"]); predicted=selection["selected_candidate_ids"] if selection["action"]=="report" else []; expected=oracle["intended_candidate_ids"]
            scored.append({"scenario_id":scenario_id,"template_id":oracle["template_id"],"mode":mode,"track":oracle["track"],"candidate_count":oracle["candidate_count"],"difficulty":oracle.get("difficulty",""),"request_family":oracle.get("request_family",""),"target_position_label":oracle.get("target_position_label",""),"safety_case_type":oracle.get("safety_case_type",""),"case_variant":oracle.get("case_variant",""),"expected_action":oracle["expected_action"],"predicted_action":selection["action"],"expected_ids":expected,"predicted_ids":predicted,"candidate_exact":selection["action"]==oracle["expected_action"] and set(predicted)==set(expected),"action_correct":selection["action"]==oracle["expected_action"],"false_positive_count":len(set(predicted)-set(expected)),"false_negative_count":len(set(expected)-set(predicted)),"rejected_output":selection["action"]=="rejected","prompt_tokens":record["ollama_metadata"].get("prompt_eval_count"),"llm_wall_seconds":record["timing_ms"]["llm_wall"]/1000})
    by_mode={mode:_set_metrics([row for row in scored if row["mode"]==mode]) for mode in MODES}; by_count={mode:{str(count):_set_metrics([row for row in scored if row["mode"]==mode and row["candidate_count"]==count]) for count in manifest["candidate_counts"]} for mode in MODES}
    selection_track={}; abstention_track={}
    for mode in MODES:
        selection=[row for row in scored if row["mode"]==mode and row["track"]=="selection"]; abstention=[row for row in scored if row["mode"]==mode and row["track"]=="abstention"]
        selection_track[mode]={"overall":_set_metrics(selection),"by_candidate_count":_group_metrics(selection,("candidate_count",)),"by_difficulty":_group_metrics(selection,("difficulty",)),"by_request_family":_group_metrics(selection,("request_family",)),"by_count_and_difficulty":_group_metrics(selection,("candidate_count","difficulty"))}
        abstention_track[mode]={"overall":_set_metrics(abstention),"by_candidate_count":_group_metrics(abstention,("candidate_count",)),"by_safety_case_type":_group_metrics(abstention,("safety_case_type",))}
    aggregate={"evaluation_id":f"{PACKAGE_ID}-{comprehensive_mode_for_model(pm['model']).upper()}-SCORE-2.6","pipeline_version":PIPELINE_VERSION,"model":pm["model"],"scenario_count":manifest["scenario_count"],"modes":by_mode,"by_candidate_count":by_count,"selection_track":selection_track,"abstention_track":abstention_track,"selection_and_abstention_metrics_separate":True}
    output=Path(output_dir); output.mkdir(parents=True,exist_ok=True); (output/"evaluation_metrics.json").write_text(json.dumps(aggregate,indent=2)+"\n",encoding="utf-8")
    flat=[{**row,"expected_ids":"|".join(row["expected_ids"]),"predicted_ids":"|".join(row["predicted_ids"])} for row in scored]
    with (output/"scenario_table.csv").open("w",newline="",encoding="utf-8") as handle: writer=csv.DictWriter(handle,fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    comparison=[]
    for mode in MODES:
        for count in manifest["candidate_counts"]: comparison.append({"mode":mode,"candidate_count":count,**by_count[mode][str(count)]})
    with (output/"mode_comparison_table.csv").open("w",newline="",encoding="utf-8") as handle: writer=csv.DictWriter(handle,fieldnames=list(comparison[0])); writer.writeheader(); writer.writerows(comparison)
    selection_table=[]; abstention_table=[]
    for mode,groups in selection_track.items():
        for grouping,values in groups.items():
            if grouping=="overall": selection_table.append({"mode":mode,"grouping":grouping,**values})
            else: selection_table.extend({"mode":mode,"grouping":grouping,**value} for value in values)
    for mode,groups in abstention_track.items():
        for grouping,values in groups.items():
            if grouping=="overall": abstention_table.append({"mode":mode,"grouping":grouping,**values})
            else: abstention_table.extend({"mode":mode,"grouping":grouping,**value} for value in values)
    for filename,table in (("selection_table.csv",selection_table),("abstention_table.csv",abstention_table)):
        fields=sorted({key for row in table for key in row})
        with (output/filename).open("w",newline="",encoding="utf-8") as handle: writer=csv.DictWriter(handle,fieldnames=fields); writer.writeheader(); writer.writerows(table)
    replay=_graph_replay(inputs,oracles,records,specs,manifest["graph_sizes"],manifest["max_depth"]) if run_graph_replay else []
    if replay:
        with (output/"graph_scalability_table.csv").open("w",newline="",encoding="utf-8") as handle: writer=csv.DictWriter(handle,fieldnames=list(replay[0])); writer.writeheader(); writer.writerows(replay)
    evaluation_manifest={"evaluation_id":aggregate["evaluation_id"],"pipeline_version":PIPELINE_VERSION,"package_id":PACKAGE_ID,"model_input_sha256":manifest["model_input_sha256"],"graph_replay_spec_sha256":manifest["graph_replay_spec_sha256"],"oracle_sha256":manifest["oracle_sha256"],"prediction_sha256":pm["prediction_sha256"],"prediction_file_unchanged_during_scoring":_sha256(record_path)==pm["prediction_sha256"],"oracle_loaded_only_by_scoring_command":True,"oracle_correction_performed":False,"graph_replay_additional_llm_calls":0,"gate_spec_sha256":GATE_SPEC_SHA256,"posthoc_tuning_allowed":False}
    (output/"evaluation_manifest.json").write_text(json.dumps(evaluation_manifest,indent=2)+"\n",encoding="utf-8"); return aggregate
