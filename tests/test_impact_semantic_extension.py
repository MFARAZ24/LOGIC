from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from aeroecad.impact_load_scaling import _read_jsonl
from aeroecad.impact_semantic_extension import INPUT_FILE, ORACLE_FILE, PREDICTION_FILE
from aeroecad.impact_semantic_extension import audit_semantic_prompts, prepare_semantic_package
from aeroecad.impact_semantic_extension import run_semantic_predictions, score_semantic_predictions, token_lexical
from aeroecad.impact_semantic_gate import apply_evidence_gate
from aeroecad.ollama import OllamaResponse


class _FirstCandidateClient:
    def ensure_models(self, requested: list[str]) -> list[str]: return requested

    def chat(self, model: str, system: str, user: str, **_: object) -> OllamaResponse:
        payload=json.loads(user); selected=[payload["candidate_inventory"][0]["candidate_id"]]
        content=json.dumps({"action":"report","selected_candidate_ids":selected,"rationale":"Deterministic test response."})
        return OllamaResponse(content,{"prompt_eval_count":500,"eval_count":20,"done_reason":"stop"})


def _package(tmp_path: Path) -> Path:
    package=tmp_path/"package"; prepare_semantic_package(package,graph_sizes=(400,800)); return package


def test_semantic_extension_is_paired_balanced_and_oracle_separated(tmp_path: Path) -> None:
    package=_package(tmp_path); manifest=json.loads((package/"package_manifest.json").read_text()); inputs=_read_jsonl(package/INPUT_FILE); oracles=_read_jsonl(package/ORACLE_FILE)
    assert manifest["scenario_count"]==len(inputs)==len(oracles)==48
    assert manifest["candidate_counts"]==[4,16,64] and manifest["planned_total_llm_calls"]==144
    assert manifest["all_methods_receive_identical_inputs"] is True and manifest["posthoc_tuning_allowed"] is False
    assert {row["semantic_family"] for row in oracles}=={"exact_alias","functional_paraphrase","relational_paraphrase","semantic_multi"}
    groups=defaultdict(list)
    for row in oracles: groups[row["template_id"]].append(row)
    assert len(groups)==16 and all({x["candidate_count"] for x in group}=={4,16,64} for group in groups.values())
    text=(package/INPUT_FILE).read_text()
    for key in ("expected_action","intended_candidate_ids","semantic_family","target_position"): assert key not in text


def test_semantic_extension_separates_literal_and_semantic_evidence(tmp_path: Path) -> None:
    package=_package(tmp_path); inputs={x["scenario_id"]:x for x in _read_jsonl(package/INPUT_FILE)}; oracles=_read_jsonl(package/ORACLE_FILE)
    exact=[x for x in oracles if x["semantic_family"]=="exact_alias"]
    semantic=[x for x in oracles if x["semantic_family"]=="relational_paraphrase"]
    assert all(set(token_lexical(inputs[x["scenario_id"]]["engineering_change_request"]["text"],inputs[x["scenario_id"]]["change_inventory"])["selected_candidate_ids"])==set(x["intended_candidate_ids"]) for x in exact)
    semantic_exact=0
    for row in semantic:
        gate=apply_evidence_gate(inputs[row["scenario_id"]]["engineering_change_request"]["text"],inputs[row["scenario_id"]]["change_inventory"],{"action":"abstain","selected_candidate_ids":[],"rationale":""})[1]
        semantic_exact+=gate["action"]=="report" and set(gate["selected_candidate_ids"])==set(row["intended_candidate_ids"])
    assert semantic_exact==0


def test_semantic_extension_audit_prediction_and_offline_score(tmp_path: Path) -> None:
    package=_package(tmp_path); audit=audit_semantic_prompts(package,tmp_path/"audit")
    assert audit["scenario_count"]==48 and audit["all_fit_context"] is True and audit["llm_calls"]==0 and audit["oracle_file_read"] is False
    predictions,scores=tmp_path/"predictions",tmp_path/"scores"; manifest=run_semantic_predictions("test:7b",package,predictions,client=_FirstCandidateClient())
    assert manifest["llm_call_count"]==48 and manifest["prediction_complete"] is True and manifest["oracle_file_read"] is False
    records=_read_jsonl(predictions/PREDICTION_FILE); assert all(set(x["selections"])=={"token_lexical","gate_only","ungated_llm","evidence_gate"} for x in records)
    metrics=score_semantic_predictions(package,predictions,scores)
    assert set(metrics["modes"])=={"all_difference","token_lexical","gate_only","ungated_llm","evidence_gate","oracle_root"}
    assert metrics["modes"]["oracle_root"]["candidate_exact_accuracy"]==1.0
    graph=list(csv.DictReader((scores/"graph_scalability_table.csv").open()))
    assert len(graph)==48*6*2 and {int(x["graph_size"]) for x in graph}=={400,800}
