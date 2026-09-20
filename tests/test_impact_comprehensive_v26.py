from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import pytest

from aeroecad.impact_comprehensive_v26 import INPUT_FILE, ORACLE_FILE, PREDICTION_FILE
from aeroecad.impact_comprehensive_v26 import audit_comprehensive_prompts, prepare_comprehensive_package
from aeroecad.impact_comprehensive_v26 import run_comprehensive_predictions, score_comprehensive_predictions
from aeroecad.impact_load_scaling import _read_jsonl
from aeroecad.ollama import OllamaResponse


class _ExactClient:
    def ensure_models(self, requested: list[str]) -> list[str]: return requested

    def chat(self, model: str, system: str, user: str, **_: object) -> OllamaResponse:
        payload=json.loads(user); request=payload["engineering_change_request"]; selected=[]
        for candidate in payload["candidate_inventory"]:
            entity=candidate["entity_ids"][0]; change=candidate["changes"][0]
            if entity in request and str(change["before"]) in request and str(change["after"]) in request: selected.append(candidate["candidate_id"])
        content=json.dumps({"action":"report" if selected else "abstain","selected_candidate_ids":selected,"rationale":"Exact deterministic test response."})
        return OllamaResponse(content,{"prompt_eval_count":500,"eval_count":20,"done_reason":"stop"})


def _package(tmp_path: Path) -> Path:
    package=tmp_path/"package"; prepare_comprehensive_package(package,graph_sizes=(400,800)); return package


def test_v26_is_balanced_paired_and_oracle_separated(tmp_path: Path) -> None:
    package=_package(tmp_path); manifest=json.loads((package/"package_manifest.json").read_text()); inputs=_read_jsonl(package/INPUT_FILE); oracles=_read_jsonl(package/ORACLE_FILE)
    assert manifest["candidate_counts"]==[4,16,64] and manifest["graph_sizes"]==[400,800]
    assert manifest["scenario_count"]==len(inputs)==len(oracles)==120
    assert manifest["selection_scenario_count"]==96 and manifest["abstention_scenario_count"]==24
    assert manifest["planned_total_llm_calls"]==360 and manifest["graph_replay_requires_additional_llm_calls"] is False
    assert manifest["model_receives_oracle"] is False and manifest["gate_receives_oracle"] is False
    text=(package/INPUT_FILE).read_text()
    for key in ("expected_action","intended_candidate_ids","difficulty","request_family","safety_case_type"): assert key not in text


def test_v26_templates_preserve_requests_and_targets_across_loads(tmp_path: Path) -> None:
    package=_package(tmp_path); inputs={row["scenario_id"]:row for row in _read_jsonl(package/INPUT_FILE)}; groups=defaultdict(list)
    for oracle in _read_jsonl(package/ORACLE_FILE): groups[oracle["template_id"]].append(oracle)
    assert len(groups)==40 and all({row["candidate_count"] for row in group}=={4,16,64} for group in groups.values())
    for group in groups.values():
        requests={inputs[row["scenario_id"]]["engineering_change_request"]["text"] for row in group}; intended={tuple(row["intended_candidate_ids"]) for row in group}
        assert len(requests)==len(intended)==1


def test_v26_contains_all_request_and_safety_families(tmp_path: Path) -> None:
    oracles=_read_jsonl(_package(tmp_path)/ORACLE_FILE)
    assert {row.get("request_family") for row in oracles if row["track"]=="selection"}=={"explicit_single","paraphrased_functional","multi_change","same_entity_distractor"}
    assert {row.get("safety_case_type") for row in oracles if row["track"]=="abstention"}=={"ambiguous","unmatched","underspecified","conflicting"}
    inputs={row["scenario_id"]:row for row in _read_jsonl(_package(tmp_path)/INPUT_FILE)}
    same=[row for row in oracles if row.get("request_family")=="same_entity_distractor"]
    assert all(any(item["change_type"]=="component_attribute_revision" for item in inputs[row["scenario_id"]]["change_inventory"]) for row in same)
    other=[row for row in oracles if row.get("request_family") and row.get("request_family")!="same_entity_distractor"]
    assert all(not any(item["change_type"]=="component_attribute_revision" for item in inputs[row["scenario_id"]]["change_inventory"]) for row in other)


def test_v26_audit_prediction_gate_and_offline_score(tmp_path: Path) -> None:
    package=_package(tmp_path); audit=audit_comprehensive_prompts(package,tmp_path/"audit")
    assert audit["scenario_count"]==120 and audit["llm_calls"]==0 and audit["oracle_file_read"] is False and audit["all_fit_context"] is True
    predictions,scores=tmp_path/"predictions",tmp_path/"scores"; manifest=run_comprehensive_predictions("test:7b",package,predictions,client=_ExactClient())
    assert manifest["llm_call_count"]==120 and manifest["derived_mode_llm_call_count"]==0 and manifest["oracle_file_read"] is False
    records=_read_jsonl(predictions/PREDICTION_FILE); assert all(set(row["selections"])=={"ungated_llm","evidence_gate","lexical_baseline"} for row in records)
    metrics=score_comprehensive_predictions(package,predictions,scores,run_graph_replay=True)
    assert metrics["scenario_count"]==120 and set(metrics["modes"])=={"all_difference","lexical_baseline","ungated_llm","evidence_gate","oracle_root"}
    assert metrics["modes"]["oracle_root"]["candidate_exact_accuracy"]==1.0
    graph_rows=list(csv.DictReader((scores/"graph_scalability_table.csv").open()))
    assert len(graph_rows)==120*5*2 and {int(row["graph_size"]) for row in graph_rows}=={400,800}
    assert {"root_f1","affected_f1","typed_path_f1"} <= set(graph_rows[0])
    assert (scores/"selection_table.csv").is_file() and (scores/"abstention_table.csv").is_file()
    with (predictions/PREDICTION_FILE).open("a") as handle: handle.write("{}\n")
    with pytest.raises(ValueError,match="identity or hash"): score_comprehensive_predictions(package,predictions,tmp_path/"tampered",False)
