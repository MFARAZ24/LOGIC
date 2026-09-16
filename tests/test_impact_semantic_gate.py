from __future__ import annotations

import json
from pathlib import Path

import pytest

from aeroecad.impact_semantic_gate import (
    DESIGN_FILE,
    GATE_SPEC_SHA256,
    INPUT_FILE,
    MODES,
    ORACLE_FILE,
    PACKAGE_MANIFEST,
    PREDICTION_FILE,
    PREDICTION_MANIFEST,
    apply_evidence_gate,
    prepare_gate_package,
    run_gate_predictions,
    score_gate_predictions,
)
from aeroecad.impact_topology_disambiguation import INPUT_FILES, prepare_topology_package
from aeroecad.ollama import OllamaResponse


class SelectAllClient:
    def __init__(self) -> None:
        self.calls = 0

    def ensure_models(self, requested: list[str]) -> list[str]:
        return requested

    def chat(self, model: str, system: str, user: str, **kwargs: object) -> OllamaResponse:
        self.calls += 1
        payload = json.loads(user)
        selected = [item["candidate_id"] for item in payload["candidate_inventory"]]
        content = json.dumps({"action": "report", "selected_candidate_ids": selected, "rationale": "Report every observed edit."})
        metadata = {"prompt_eval_count": len(user) // 4, "eval_count": 20, "done_reason": "stop"}
        return OllamaResponse(content, metadata)


def _read(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_gate_package_is_prospective_oracle_separated_and_distinct_from_v22(tmp_path: Path) -> None:
    package, predecessor = tmp_path / "v23", tmp_path / "v22"
    manifest = prepare_gate_package(package)
    prepare_topology_package(predecessor, cases_per_type=4)
    inputs = _read(package / INPUT_FILE)
    old_inputs = _read(predecessor / INPUT_FILES["local_graph_delta"])
    assert manifest["scenario_count"] == 35 and manifest["heldout"] is True
    assert manifest["gate_spec_sha256"] == GATE_SPEC_SHA256 and manifest["posthoc_tuning_allowed"] is False
    assert manifest["model_receives_oracle"] is False and manifest["gate_receives_oracle"] is False
    assert not ({row["engineering_change_request"]["text"] for row in inputs} & {row["engineering_change_request"]["text"] for row in old_inputs})
    text = (package / INPUT_FILE).read_text(encoding="utf-8")
    assert not any(key in text for key in ("intent_case_type", "expected_action", "intended_candidate_ids", "affected_node_ids"))
    assert set(path.name for path in package.iterdir()) == {INPUT_FILE, DESIGN_FILE, ORACLE_FILE, PACKAGE_MANIFEST}


def test_gate_uses_distinguishing_anchors_and_never_adds_candidates(tmp_path: Path) -> None:
    package = tmp_path / "package"; prepare_gate_package(package)
    inputs = _read(package / INPUT_FILE); oracles = {row["scenario_id"]: row for row in _read(package / ORACLE_FILE)}
    for row in inputs:
        all_ids = [item["candidate_id"] for item in row["change_inventory"]]
        raw = {"action": "report", "selected_candidate_ids": all_ids, "rationale": "all"}
        gated, gate_only, diagnostics = apply_evidence_gate(row["engineering_change_request"]["text"], row["change_inventory"], raw)
        expected = oracles[row["scenario_id"]]["intended_candidate_ids"]
        case_type = oracles[row["scenario_id"]]["intent_case_type"]
        if case_type == "functional_paraphrased":
            assert gate_only["selected_candidate_ids"] == [] and gated["selected_candidate_ids"] == []
        else:
            assert set(gate_only["selected_candidate_ids"]) == set(expected)
            assert set(gated["selected_candidate_ids"]) == set(expected)
        assert diagnostics["candidate_addition_performed"] is False
        assert set(gated["selected_candidate_ids"]) <= set(raw["selected_candidate_ids"])


def test_prediction_runs_without_oracle_and_scores_three_modes(tmp_path: Path) -> None:
    package, predictions, scores = tmp_path / "package", tmp_path / "predictions", tmp_path / "scores"
    prepare_gate_package(package); oracle = (package / ORACLE_FILE).read_bytes(); (package / ORACLE_FILE).unlink()
    client = SelectAllClient()
    manifest = run_gate_predictions(model="llama3.1:8b", package_dir=package, output_dir=predictions, client=client)
    assert client.calls == 35 and manifest["oracle_file_read"] is False and manifest["prediction_complete"] is True
    run_gate_predictions(model="llama3.1:8b", package_dir=package, output_dir=predictions, client=client)
    assert client.calls == 35
    records = _read(predictions / PREDICTION_FILE)
    assert all(set(row["selections"]) == set(MODES) for row in records)
    assert not any(key in (predictions / PREDICTION_FILE).read_text(encoding="utf-8") for key in ("intent_case_type", "expected_action", "intended_candidate_ids"))
    (package / ORACLE_FILE).write_bytes(oracle)
    metrics = score_gate_predictions(package, predictions, scores)
    assert metrics["modes"]["ungated_llm"]["candidate_exact_accuracy"] == 0.0
    assert metrics["modes"]["evidence_gate"]["candidate_exact_accuracy"] == pytest.approx(6 / 7)
    assert metrics["modes"]["gate_only"]["candidate_exact_accuracy"] == pytest.approx(6 / 7)
    assert metrics["modes"]["evidence_gate"]["unwarranted_report_rate"] == 0.0
    score_manifest = json.loads((scores / "evaluation_manifest.json").read_text(encoding="utf-8"))
    assert score_manifest["oracle_loaded_only_by_scoring_command"] is True
    assert score_manifest["oracle_correction_performed"] is False


def test_gate_preserves_model_abstention_and_rejection(tmp_path: Path) -> None:
    package = tmp_path / "package"; prepare_gate_package(package)
    row = _read(package / INPUT_FILE)[0]
    abstain = {"action": "abstain", "selected_candidate_ids": [], "rationale": "none"}
    rejected = {"action": "rejected", "selected_candidate_ids": [], "rationale": ""}
    gated_abstain, _, diag_abstain = apply_evidence_gate(row["engineering_change_request"]["text"], row["change_inventory"], abstain)
    gated_rejected, _, diag_rejected = apply_evidence_gate(row["engineering_change_request"]["text"], row["change_inventory"], rejected)
    assert gated_abstain == abstain and diag_abstain["reason"] == "preserved_model_abstention"
    assert gated_rejected == rejected and diag_rejected["reason"] == "preserved_rejection"


def test_gate_rejects_tampered_inputs_and_context_reuse(tmp_path: Path) -> None:
    package, predictions = tmp_path / "package", tmp_path / "predictions"
    prepare_gate_package(package); client = SelectAllClient()
    run_gate_predictions(package_dir=package, output_dir=predictions, client=client)
    with pytest.raises(ValueError, match="provenance mismatch"):
        run_gate_predictions(package_dir=package, output_dir=predictions, num_ctx=4096, client=client)
    input_path = package / INPUT_FILE; input_path.write_text(input_path.read_text(encoding="utf-8") + "{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="package hash mismatch"):
        run_gate_predictions(package_dir=package, output_dir=tmp_path / "tampered", client=SelectAllClient())
