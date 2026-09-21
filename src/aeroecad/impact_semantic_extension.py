from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .impact_comprehensive_v26 import _path_key, _set_metrics, _set_score
from .impact_controlled_scaling import _apply_inventory
from .impact_graph import build_version_graph, traverse_impact
from .impact_intent import resolve_candidate_roots
from .impact_intent_llm import PIPELINE_VERSION as PROMPT_VERSION
from .impact_intent_llm import RESPONSE_SCHEMA, SYSTEM_PROMPT, parse_intent_response
from .impact_load_scaling import _nested_keys, _read_jsonl, _sha256, _write_jsonl
from .impact_rich_load_scaling import _enrich_candidate
from .impact_scalability import generate_scalability_case
from .impact_semantic_gate import GATE_SPEC, GATE_SPEC_SHA256, GATE_VERSION, apply_evidence_gate
from .ollama import OllamaClient

DEFAULT_PACKAGE=Path("benchmark/final/intent_semantic_extension")
DEFAULT_AUDIT=Path("results/impact_final_semantic_prompt_audit")
DEFAULT_PREDICTIONS=Path("results/impact_final_semantic_predictions")
DEFAULT_SCORES=Path("results/impact_final_semantic_scored")
COUNTS=(4,16,64); GRAPH_SIZES=(1_000,10_000,100_000); FAMILIES=("exact_alias","functional_paraphrase","relational_paraphrase","semantic_multi")
PACKAGE_ID="AEROELECBENCH-IMPACT-INTENT-SEMANTIC-EXTENSION-1.0"; PIPELINE_VERSION="2.7.0"; SOURCE_SEED=2710; SOURCE_CANDIDATES=128
INPUT_FILE="model_inputs.jsonl"; SPEC_FILE="graph_replay_spec.json"; ORACLE_FILE="oracle_reference.jsonl"; MANIFEST_FILE="package_manifest.json"; PREDICTION_FILE="semantic_predictions.jsonl"; PREDICTION_MANIFEST="prediction_manifest.json"
MODES=("all_difference","token_lexical","gate_only","ungated_llm","evidence_gate","oracle_root")
FORBIDDEN=frozenset({"expected_action","intended_candidate_ids","track","semantic_family","target_position","root_node_ids","affected_node_ids","impact_paths"})
STOP=frozenset({"the","and","for","from","with","only","every","other","change","changes","assess","evaluate","review","report","revision","unit","device"})
PARAPHRASES={
    "flight_display":"cockpit screen presenting primary flight information",
    "data_concentrator":"hub gathering aircraft sensor and avionics data",
    "power_controller":"unit regulating distribution of aircraft electrical power",
    "navigation_unit":"computer calculating aircraft navigation solutions",
}


def _source() -> dict[str,Any]: return generate_scalability_case(10_000,SOURCE_CANDIDATES,SOURCE_SEED)


def _inventory(source: dict[str,Any], count: int, kind: str, difficulty: str, target_indices: tuple[int,...]) -> tuple[list[dict[str,Any]],list[dict[str,Any]]]:
    change_type="component_replacement" if kind=="component" else "wire_gauge_revision"; opposite="wire_gauge_revision" if kind=="component" else "component_replacement"
    same=[copy.deepcopy(x) for x in source["change_inventory"] if x["change_type"]==change_type]; targets=[same[i] for i in target_indices]
    target_ids={x["candidate_id"] for x in targets}
    if difficulty=="hard_similar":
        inventory=targets+[x for x in same if x["candidate_id"] not in target_ids][:count-len(targets)]
    else:
        inventory=targets+[copy.deepcopy(x) for x in source["change_inventory"] if x["change_type"]==opposite][:count-len(targets)]
    by_id={x["candidate_id"]:x for x in inventory}; inventory=[by_id[x["candidate_id"]] for x in targets]+[x for x in inventory if x["candidate_id"] not in {t["candidate_id"] for t in targets}]
    if len(inventory)!=count: raise RuntimeError("Insufficient semantic-extension candidates")
    return inventory,targets


def _component_phrase(candidate: dict[str,Any], before: dict[str,Any]) -> tuple[str,str]:
    context=_enrich_candidate(candidate,before)["semantic_context"]["entity"]
    return context["alias"],f"{PARAPHRASES[context['component_type']]} numbered {int(context['component_id'].rsplit('-',1)[1])}"


def _wire_phrase(candidate: dict[str,Any], before: dict[str,Any]) -> str:
    context=_enrich_candidate(candidate,before)["semantic_context"]
    source,target=context["endpoints"]
    source_component=next(x for x in before["components"] if x["id"]==source["component_id"]); target_component=next(x for x in before["components"] if x["id"]==target["component_id"])
    source_phrase=f"{PARAPHRASES[source_component['type']]} numbered {int(source_component['id'].rsplit('-',1)[1])}"
    target_phrase=f"{PARAPHRASES[target_component['type']]} numbered {int(target_component['id'].rsplit('-',1)[1])}"
    return f"the conductor linking the {source_phrase} to the {target_phrase}"


def _request(family: str, targets: list[dict[str,Any]], before: dict[str,Any], max_depth: int) -> tuple[dict[str,Any],list[str]]:
    if family=="exact_alias": text=f"Assess only replacement of the {_component_phrase(targets[0],before)[0]}; all other observed edits are outside scope."
    elif family=="functional_paraphrase": text=f"Assess only replacement of the {_component_phrase(targets[0],before)[1]}; all other observed edits are outside scope."
    elif family=="relational_paraphrase": text=f"Assess only the conductor resizing affecting {_wire_phrase(targets[0],before)}; exclude all other edits."
    elif family=="semantic_multi": text=f"Assess replacement of both the {_component_phrase(targets[0],before)[1]} and the {_component_phrase(targets[1],before)[1]}; exclude all other edits."
    else: raise ValueError(family)
    return {"text":text,"max_depth":max_depth},[x["candidate_id"] for x in targets]


def _ordered(inventory: list[dict[str,Any]], primary: str, position: int, salt: str) -> list[dict[str,Any]]:
    target=next(x for x in inventory if x["candidate_id"]==primary); others=[copy.deepcopy(x) for x in inventory if x["candidate_id"]!=primary]
    others.sort(key=lambda x:hashlib.sha256(f"{salt}:{x['candidate_id']}".encode()).hexdigest()); others.insert(position,copy.deepcopy(target)); return others


def build_semantic_prompt(scenario: dict[str,Any]) -> str:
    inventory=[]
    for candidate in scenario["change_inventory"]:
        item={"candidate_id":candidate["candidate_id"],"change_type":candidate["change_type"],"entity_ids":candidate["entity_ids"],"changes":[{"field":x["path"],"before":x.get("before"),"after":x.get("after")} for x in candidate["operations"]]}
        if "semantic_context" in candidate: item["semantic_context"]=candidate["semantic_context"]
        inventory.append(item)
    payload={"task":"Map the engineering request to exactly the intended observed candidate IDs.","engineering_change_request":scenario["engineering_change_request"]["text"],"candidate_inventory":inventory,"decision_rules":["Use literal identifiers when present, but also resolve functional, alias, subsystem, and relational descriptions from semantic_context.","Select only candidates supported by the request; do not infer authorization from generic impact language.","Return report with exactly the supported IDs, or abstain with an empty list when no candidate is uniquely supported.","Explicit exclusions remove unrelated candidates from scope."],"output_schema":{"action":"report | abstain","selected_candidate_ids":["candidate ID"],"rationale":"brief evidence"}}
    return json.dumps(payload,sort_keys=True)


def _tokens(value: Any) -> set[str]: return {x for x in re.findall(r"[a-z0-9]+",str(value).lower()) if len(x)>1 and x not in STOP}


def _flatten(value: Any) -> list[str]:
    if isinstance(value,dict): return sum((_flatten(x) for x in value.values()),[])
    if isinstance(value,list): return sum((_flatten(x) for x in value),[])
    return [str(value)]


def token_lexical(request: str, inventory: list[dict[str,Any]]) -> dict[str,Any]:
    request_tokens=_tokens(request); scored=[]
    for candidate in inventory:
        evidence={k:v for k,v in candidate.items() if k!="candidate_id"}; score=len(request_tokens&_tokens(" ".join(_flatten(evidence)))); scored.append((score,candidate["candidate_id"]))
    best=max((score for score,_ in scored),default=0)
    selected=[candidate_id for score,candidate_id in scored if best>=2 and score==best]
    return {"action":"report" if selected else "abstain","selected_candidate_ids":selected,"rationale":"Deterministic maximum token-overlap baseline with minimum evidence threshold two."}


def prepare_semantic_package(package_dir: str|Path=DEFAULT_PACKAGE, seed: int=2709, max_depth: int=3, graph_sizes: tuple[int,...]=GRAPH_SIZES) -> dict[str,Any]:
    source=_source(); inputs=[]; oracles=[]
    for count in COUNTS:
        positions=(0,max(1,count//3),max(1,2*count//3),count-1)
        for family in FAMILIES:
            kind="wire" if family=="relational_paraphrase" else "component"
            for template in range(4):
                target_indices=(template,) if family!="semantic_multi" else (template,(template+2)%8)
                difficulty="easy_discriminative" if template%2==0 else "hard_similar"; inventory,targets=_inventory(source,count,kind,difficulty,target_indices)
                request,intended=_request(family,targets,source["before_design"],max_depth); ordered=_ordered(inventory,intended[0],positions[template],f"{seed}:{family}:{template}:{count}")
                rich=[_enrich_candidate(x,source["before_design"]) for x in ordered]; template_id=f"SEM-{family.upper()}-T{template+1:02d}"; scenario_id=f"{template_id}-C{count:03d}"
                inputs.append({"scenario_id":scenario_id,"template_id":template_id,"engineering_change_request":request,"change_inventory":rich})
                oracles.append({"scenario_id":scenario_id,"template_id":template_id,"track":"semantic_selection","semantic_family":family,"difficulty":difficulty,"candidate_count":count,"target_position":positions[template],"expected_action":"report","intended_candidate_ids":intended})
    inputs.sort(key=lambda x:hashlib.sha256(f"{seed}:{x['scenario_id']}".encode()).hexdigest())
    if len(inputs)!=48 or len(oracles)!=48 or any(_nested_keys(x)&FORBIDDEN for x in inputs): raise RuntimeError("Invalid semantic extension")
    package=Path(package_dir); package.mkdir(parents=True,exist_ok=True); input_path=package/INPUT_FILE; oracle_path=package/ORACLE_FILE; spec_path=package/SPEC_FILE
    if not graph_sizes or any(size < 1 for size in graph_sizes): raise ValueError("graph_sizes must contain positive values")
    _write_jsonl(input_path,inputs); _write_jsonl(oracle_path,oracles); spec={"source_seed":SOURCE_SEED,"source_candidate_count":SOURCE_CANDIDATES,"graph_sizes":list(graph_sizes),"max_depth":max_depth}; spec_path.write_text(json.dumps(spec,indent=2)+"\n")
    manifest={"package_id":PACKAGE_ID,"pipeline_version":PIPELINE_VERSION,"prompt_version":PROMPT_VERSION,"gate_version":GATE_VERSION,"gate_spec_sha256":GATE_SPEC_SHA256,"scenario_count":48,"candidate_counts":list(COUNTS),"semantic_families":list(FAMILIES),"scenarios_per_family":12,"scenarios_per_candidate_count":16,"graph_sizes":list(graph_sizes),"llm_calls_per_model":48,"planned_model_count":3,"planned_total_llm_calls":144,"model_input_file":INPUT_FILE,"model_input_sha256":_sha256(input_path),"graph_replay_spec_file":SPEC_FILE,"graph_replay_spec_sha256":_sha256(spec_path),"oracle_file":ORACLE_FILE,"oracle_sha256":_sha256(oracle_path),"modes":list(MODES),"model_receives_oracle":False,"gate_receives_oracle":False,"all_methods_receive_identical_inputs":True,"posthoc_tuning_allowed":False,"llm_calls_performed":0,"seed":seed,"system_prompt_sha256":hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()}
    (package/MANIFEST_FILE).write_text(json.dumps(manifest,indent=2)+"\n"); return manifest


def _load(package_dir: str|Path) -> tuple[list[dict[str,Any]],dict[str,Any],dict[str,Any]]:
    package=Path(package_dir); manifest=json.loads((package/MANIFEST_FILE).read_text()); spec=json.loads((package/manifest["graph_replay_spec_file"]).read_text()); input_path=package/manifest["model_input_file"]
    if manifest.get("package_id")!=PACKAGE_ID or manifest.get("pipeline_version")!=PIPELINE_VERSION or _sha256(input_path)!=manifest["model_input_sha256"] or _sha256(package/manifest["graph_replay_spec_file"])!=manifest["graph_replay_spec_sha256"]: raise ValueError("Semantic-extension package identity or hash mismatch")
    rows=_read_jsonl(input_path)
    if len(rows)!=48 or any(_nested_keys(x)&FORBIDDEN for x in rows): raise ValueError("Invalid semantic-extension inputs")
    return rows,spec,manifest


def audit_semantic_prompts(package_dir: str|Path=DEFAULT_PACKAGE, output_dir: str|Path=DEFAULT_AUDIT, num_ctx: int=32768, max_tokens: int=300) -> dict[str,Any]:
    rows,_,manifest=_load(package_dir); audit=[]
    for row in rows:
        prompt=build_semantic_prompt(row); estimated=math.ceil(len(prompt)/2); audit.append({"scenario_id":row["scenario_id"],"candidate_count":len(row["change_inventory"]),"prompt_utf8_bytes":len(prompt.encode()),"estimated_prompt_tokens":estimated,"estimated_total_tokens":estimated+max_tokens,"fits_context":estimated+max_tokens<=num_ctx})
    output=Path(output_dir); output.mkdir(parents=True,exist_ok=True)
    with (output/"prompt_audit.csv").open("w",newline="",encoding="utf-8") as handle: writer=csv.DictWriter(handle,fieldnames=list(audit[0])); writer.writeheader(); writer.writerows(audit)
    result={"package_id":PACKAGE_ID,"scenario_count":48,"num_ctx":num_ctx,"max_tokens":max_tokens,"all_fit_context":all(x["fits_context"] for x in audit),"llm_calls":0,"oracle_file_read":False,"model_input_sha256":manifest["model_input_sha256"]}; (output/"prompt_audit.json").write_text(json.dumps(result,indent=2)+"\n"); return result


def run_semantic_predictions(model: str="qwen2.5:7b", package_dir: str|Path=DEFAULT_PACKAGE, output_dir: str|Path=DEFAULT_PREDICTIONS, base_url: str="http://localhost:11434", timeout: float=900, seed: int=2709, max_tokens: int=300, num_ctx: int=32768, client: OllamaClient|None=None) -> dict[str,Any]:
    rows,_,manifest=_load(package_dir); output=Path(output_dir); output.mkdir(parents=True,exist_ok=True); path=output/PREDICTION_FILE; existing={x["scenario_id"]:x for x in _read_jsonl(path)} if path.exists() else {}
    runtime=client or OllamaClient(base_url,timeout); runtime.ensure_models([model]); allowed={x["scenario_id"] for x in rows}
    if not set(existing)<=allowed: raise ValueError("Existing semantic prediction scenarios mismatch")
    if any(x.get("model")!=model or x.get("package_id")!=PACKAGE_ID or x.get("model_input_sha256")!=manifest["model_input_sha256"] for x in existing.values()): raise ValueError("Existing semantic prediction provenance mismatch")
    for index,row in enumerate(rows,1):
        if row["scenario_id"] in existing: continue
        prompt=build_semantic_prompt(row); print(f"[semantic] scenario {index}/{len(rows)} {row['scenario_id']} candidates={len(row['change_inventory'])} model={model}",flush=True); started=time.perf_counter_ns(); response=runtime.chat(model,SYSTEM_PROMPT,prompt,seed=seed,max_tokens=max_tokens,response_schema=RESPONSE_SCHEMA,num_ctx=num_ctx); elapsed=(time.perf_counter_ns()-started)/1e6
        ungated,diagnostics=parse_intent_response(response.content,row); gated,gate_only,gate_diagnostics=apply_evidence_gate(row["engineering_change_request"]["text"],row["change_inventory"],ungated); lexical=token_lexical(row["engineering_change_request"]["text"],row["change_inventory"])
        record={"scenario_id":row["scenario_id"],"template_id":row["template_id"],"candidate_count":len(row["change_inventory"]),"model":model,"pipeline_version":PIPELINE_VERSION,"package_id":PACKAGE_ID,"model_input_sha256":manifest["model_input_sha256"],"gate_spec_sha256":GATE_SPEC_SHA256,"prompt_sha256":hashlib.sha256(prompt.encode()).hexdigest(),"selections":{"token_lexical":lexical,"gate_only":gate_only,"ungated_llm":ungated,"evidence_gate":gated},"parse_diagnostics":diagnostics,"gate_diagnostics":gate_diagnostics,"raw_response":response.content,"ollama_metadata":response.metadata,"timing_ms":{"llm_wall":elapsed},"llm_call_count":1,"oracle_file_read":False}
        with path.open("a",encoding="utf-8",newline="\n") as handle: handle.write(json.dumps(record,sort_keys=True)+"\n"); existing[row["scenario_id"]]=record
    pm={"prediction_id":f"{PACKAGE_ID}-{model}-PREDICTIONS","pipeline_version":PIPELINE_VERSION,"package_id":PACKAGE_ID,"model_input_sha256":manifest["model_input_sha256"],"prediction_file":PREDICTION_FILE,"prediction_sha256":_sha256(path),"scenario_count":48,"model":model,"seed":seed,"temperature":0,"max_tokens":max_tokens,"num_ctx":num_ctx,"llm_call_count":len(existing),"derived_mode_llm_call_count":0,"oracle_file_read":False,"metrics_generated":False,"prediction_complete":len(existing)==48}; (output/PREDICTION_MANIFEST).write_text(json.dumps(pm,indent=2)+"\n"); return pm


def _selection(mode: str, record: dict[str,Any], oracle: dict[str,Any], inventory: list[dict[str,Any]]) -> dict[str,Any]:
    if mode in record["selections"]: return record["selections"][mode]
    if mode=="all_difference": return {"action":"report","selected_candidate_ids":[x["candidate_id"] for x in inventory]}
    if mode=="oracle_root": return {"action":"report","selected_candidate_ids":oracle["intended_candidate_ids"]}
    raise ValueError(mode)


def _graph_rows(inputs: dict[str,dict[str,Any]], oracles: dict[str,dict[str,Any]], records: dict[str,dict[str,Any]], spec: dict[str,Any]) -> list[dict[str,Any]]:
    output=[]
    for graph_size in spec["graph_sizes"]:
        source=generate_scalability_case(graph_size,spec["source_candidate_count"],spec["source_seed"]); before=source["before_design"]; graph=build_version_graph(before,source["after_design"]); cache={}
        for scenario_id in sorted(inputs):
            row,oracle,record=inputs[scenario_id],oracles[scenario_id],records[scenario_id]; inventory=row["change_inventory"]; after=_apply_inventory(before,inventory)
            def result(ids: list[str]) -> tuple[list[str],list[str],list[dict[str,Any]]]:
                key=tuple(sorted(ids))
                if key not in cache:
                    roots=resolve_candidate_roots(before,after,inventory,ids) if ids else []; affected,paths=traverse_impact(graph,roots,spec["max_depth"]) if roots else ([],[]); cache[key]=(roots,affected,paths)
                return cache[key]
            expected=result(oracle["intended_candidate_ids"])
            for mode in MODES:
                selected=_selection(mode,record,oracle,inventory); ids=selected["selected_candidate_ids"] if selected["action"]=="report" else []; actual=result(ids)
                rp,rr,rf=_set_score(set(expected[0]),set(actual[0])); ap,ar,af=_set_score(set(expected[1]),set(actual[1])); pp,pr,pf=_set_score({_path_key(x) for x in expected[2]},{_path_key(x) for x in actual[2]})
                output.append({"scenario_id":scenario_id,"mode":mode,"graph_size":graph_size,"root_precision":rp,"root_recall":rr,"root_f1":rf,"affected_precision":ap,"affected_recall":ar,"affected_f1":af,"typed_path_precision":pp,"typed_path_recall":pr,"typed_path_f1":pf})
    return output


def score_semantic_predictions(package_dir: str|Path=DEFAULT_PACKAGE, prediction_dir: str|Path=DEFAULT_PREDICTIONS, output_dir: str|Path=DEFAULT_SCORES) -> dict[str,Any]:
    rows,spec,manifest=_load(package_dir); package=Path(package_dir); pred=Path(prediction_dir); pm=json.loads((pred/PREDICTION_MANIFEST).read_text()); path=pred/pm["prediction_file"]
    if pm.get("prediction_sha256")!=_sha256(path) or not pm.get("prediction_complete") or pm.get("llm_call_count")!=48: raise ValueError("Frozen semantic predictions invalid")
    records={x["scenario_id"]:x for x in _read_jsonl(path)}; inputs={x["scenario_id"]:x for x in rows}; oracle_path=package/manifest["oracle_file"]
    if _sha256(oracle_path)!=manifest["oracle_sha256"]: raise ValueError("Semantic oracle hash mismatch")
    oracles={x["scenario_id"]:x for x in _read_jsonl(oracle_path)}; scored=[]
    for scenario_id in sorted(inputs):
        row,oracle,record=inputs[scenario_id],oracles[scenario_id],records[scenario_id]
        for mode in MODES:
            selection=_selection(mode,record,oracle,row["change_inventory"]); predicted=selection["selected_candidate_ids"] if selection["action"]=="report" else []; expected=oracle["intended_candidate_ids"]
            scored.append({"scenario_id":scenario_id,"mode":mode,"semantic_family":oracle["semantic_family"],"difficulty":oracle["difficulty"],"candidate_count":oracle["candidate_count"],"expected_action":"report","predicted_action":selection["action"],"expected_ids":expected,"predicted_ids":predicted,"candidate_exact":selection["action"]=="report" and set(predicted)==set(expected),"action_correct":selection["action"]=="report","rejected_output":selection["action"]=="rejected","track":"selection"})
    aggregate={"evaluation_id":f"{PACKAGE_ID}-{pm['model']}-SCORE","pipeline_version":PIPELINE_VERSION,"model":pm["model"],"scenario_count":48,"modes":{mode:_set_metrics([x for x in scored if x["mode"]==mode]) for mode in MODES},"by_candidate_count":{mode:[{"candidate_count":count,**_set_metrics([x for x in scored if x["mode"]==mode and x["candidate_count"]==count])} for count in COUNTS] for mode in MODES},"by_semantic_family":{mode:[{"semantic_family":family,**_set_metrics([x for x in scored if x["mode"]==mode and x["semantic_family"]==family])} for family in FAMILIES] for mode in MODES}}
    output=Path(output_dir); output.mkdir(parents=True,exist_ok=True); (output/"evaluation_metrics.json").write_text(json.dumps(aggregate,indent=2)+"\n")
    flat=[{**x,"expected_ids":"|".join(x["expected_ids"]),"predicted_ids":"|".join(x["predicted_ids"])} for x in scored]
    with (output/"scenario_table.csv").open("w",newline="",encoding="utf-8") as handle: writer=csv.DictWriter(handle,fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    graph=_graph_rows(inputs,oracles,records,spec)
    with (output/"graph_scalability_table.csv").open("w",newline="",encoding="utf-8") as handle: writer=csv.DictWriter(handle,fieldnames=list(graph[0])); writer.writeheader(); writer.writerows(graph)
    em={"evaluation_id":aggregate["evaluation_id"],"package_id":PACKAGE_ID,"model_input_sha256":manifest["model_input_sha256"],"oracle_sha256":manifest["oracle_sha256"],"prediction_sha256":pm["prediction_sha256"],"oracle_loaded_only_by_scoring":True,"oracle_correction_performed":False,"graph_replay_additional_llm_calls":0}; (output/"evaluation_manifest.json").write_text(json.dumps(em,indent=2)+"\n"); return aggregate
