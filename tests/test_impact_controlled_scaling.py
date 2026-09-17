from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pytest

from aeroecad.impact_controlled_scaling import (
    INPUT_FILE,
    ORACLE_FILE,
    PREDICTION_FILE,
    audit_controlled_prompts,
    prepare_controlled_scaling_package,
    run_controlled_predictions,
    score_controlled_predictions,
)
from aeroecad.impact_load_scaling import _read_jsonl
from aeroecad.ollama import OllamaResponse


class _PerfectClient:
    def ensure_models(self, requested: list[str]) -> list[str]:
        return requested

    def chat(self, model: str, system: str, user: str, **_: object) -> OllamaResponse:
        payload = json.loads(user)
        request = payload["engineering_change_request"]
        selected = []
        for candidate in payload["candidate_inventory"]:
            entity = candidate["entity_ids"][0]
            change = candidate["changes"][0]
            exact = (
                f"{entity} from part {change['before']} to part {change['after']}"
                if candidate["change_type"] == "component_replacement" else
                f"{entity} from {change['before']} AWG to {change['after']} AWG"
            )
            if exact in request:
                selected.append(candidate["candidate_id"])
        content = json.dumps({
            "action": "report" if selected else "abstain",
            "selected_candidate_ids": selected,
            "rationale": "Deterministic exact-match test response.",
        })
        return OllamaResponse(content, {
            "total_duration": 10_000_000, "load_duration": 1_000_000,
            "prompt_eval_count": 500, "prompt_eval_duration": 4_000_000,
            "eval_count": 20, "eval_duration": 5_000_000, "done_reason": "stop",
        })


def _package(tmp_path: Path) -> Path:
    package = tmp_path / "package"
    prepare_controlled_scaling_package(package, graph_nodes=200, candidate_counts=(4, 8), seed=2509)
    return package


def test_package_has_controlled_selection_and_separate_abstention_tracks(tmp_path: Path) -> None:
    package = _package(tmp_path)
    manifest = json.loads((package / "package_manifest.json").read_text())
    inputs, oracles = _read_jsonl(package / INPUT_FILE), _read_jsonl(package / ORACLE_FILE)
    assert manifest["selection_scenario_count"] == 64
    assert manifest["abstention_scenario_count"] == 16
    assert manifest["scenario_count"] == len(inputs) == len(oracles) == 80
    assert manifest["planned_total_llm_calls"] == 240
    assert manifest["gate_applied"] is False
    assert sum(row["track"] == "selection" for row in oracles) == 64
    assert sum(row["track"] == "abstention" for row in oracles) == 16
    assert all(row["expected_action"] == "abstain" and not row["intended_candidate_ids"] for row in oracles if row["track"] == "abstention")
    model_text = (package / INPUT_FILE).read_text()
    for forbidden in ("expected_action", "intended_candidate_ids", "target_position", "difficulty", "safety_case_type"):
        assert forbidden not in model_text


def test_position_changes_only_target_location_within_each_selection_cell(tmp_path: Path) -> None:
    package = _package(tmp_path)
    inputs = {row["scenario_id"]: row for row in _read_jsonl(package / INPUT_FILE)}
    selection = [row for row in _read_jsonl(package / ORACLE_FILE) if row["track"] == "selection"]
    groups: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
    for oracle in selection:
        groups[(oracle["candidate_count"], oracle["difficulty"], oracle["base_intent_id"])].append(oracle)
    assert len(groups) == 16
    for rows in groups.values():
        assert {row["target_position_label"] for row in rows} == {"first", "early_middle", "late_middle", "last"}
        target_id = rows[0]["intended_candidate_ids"][0]
        request_texts, candidate_sets, distractor_orders = set(), set(), set()
        for oracle in rows:
            model_input = inputs[oracle["scenario_id"]]
            ids = [item["candidate_id"] for item in model_input["change_inventory"]]
            assert ids[oracle["target_position"]] == target_id
            request_texts.add(model_input["engineering_change_request"]["text"])
            candidate_sets.add(tuple(sorted(ids)))
            distractor_orders.add(tuple(item for item in ids if item != target_id))
        assert len(request_texts) == len(candidate_sets) == len(distractor_orders) == 1


def test_easy_and_hard_change_composition_but_preserve_request(tmp_path: Path) -> None:
    package = _package(tmp_path)
    inputs = {row["scenario_id"]: row for row in _read_jsonl(package / INPUT_FILE)}
    selection = [row for row in _read_jsonl(package / ORACLE_FILE) if row["track"] == "selection" and row["target_position_label"] == "first"]
    cells = {(row["candidate_count"], row["base_intent_id"], row["difficulty"]): row for row in selection}
    for candidate_count in (4, 8):
        for intent_id in ("COMPONENT-01", "COMPONENT-02", "WIRE-01", "WIRE-02"):
            easy = inputs[cells[(candidate_count, intent_id, "easy_discriminative")]["scenario_id"]]
            hard = inputs[cells[(candidate_count, intent_id, "hard_similar")]["scenario_id"]]
            assert easy["engineering_change_request"] == hard["engineering_change_request"]
            assert {item["candidate_id"] for item in easy["change_inventory"]} != {item["candidate_id"] for item in hard["change_inventory"]}
            hard_types = {item["change_type"] for item in hard["change_inventory"]}
            assert len(hard_types) == 1
            assert len({item["change_type"] for item in easy["change_inventory"]}) == 2


def test_prompt_audit_is_oracle_free_and_zero_call(tmp_path: Path) -> None:
    package = _package(tmp_path)
    audit = audit_controlled_prompts(package, tmp_path / "audit", num_ctx=32_768)
    assert audit["scenario_count"] == 80
    assert audit["llm_calls"] == 0
    assert audit["oracle_file_read"] is False
    assert audit["all_fit_context"] is True
    assert [row["candidate_count"] for row in audit["by_candidate_count"]] == [4, 8]


def test_predictions_and_offline_scores_are_hash_bound(tmp_path: Path) -> None:
    package = _package(tmp_path)
    predictions, scores = tmp_path / "predictions", tmp_path / "scores"
    manifest = run_controlled_predictions(
        model="test:7b", package_dir=package, output_dir=predictions,
        num_ctx=32_768, client=_PerfectClient(),
    )
    assert manifest["prediction_complete"] is True
    assert manifest["llm_call_count"] == 80
    assert manifest["oracle_file_read"] is False
    assert manifest["gate_applied"] is False
    metrics = score_controlled_predictions(package, predictions, scores)
    assert metrics["scenario_count"] == 80
    assert metrics["selection_track"]["overall"]["candidate_f1"] == 1.0
    assert metrics["selection_track"]["overall"]["candidate_exact_accuracy"] == 1.0
    assert metrics["abstention_track"]["overall"]["valid_abstention_rate"] == 1.0
    assert metrics["combined_action_accuracy"] == 1.0
    prediction_path = predictions / PREDICTION_FILE
    prediction_path.write_text(prediction_path.read_text() + "{}\n")
    with pytest.raises(ValueError, match="identity or hash"):
        score_controlled_predictions(package, predictions, tmp_path / "tampered")
