from __future__ import annotations

import json
from pathlib import Path

import pytest

from aeroecad.impact_topology_disambiguation import (
    DESIGN_FILE,
    INPUT_FILES,
    ORACLE_FILE,
    PACKAGE_MANIFEST,
    PREDICTION_FILE,
    PREDICTION_MANIFEST,
    REPRESENTATIONS,
    build_topology_prompt,
    prepare_topology_package,
    run_topology_predictions,
    score_topology_predictions,
)
from aeroecad.ollama import OllamaResponse


class EvidenceClient:
    def __init__(self) -> None:
        self.calls = 0

    def ensure_models(self, requested: list[str]) -> list[str]:
        return requested

    def chat(self, model: str, system: str, user: str, **kwargs: object) -> OllamaResponse:
        self.calls += 1
        payload = json.loads(user)
        request = payload["engineering_change_request"].lower()
        selected = []
        for candidate in payload["candidate_inventory"]:
            wire_ids = [value for value in candidate["entity_ids"] if value.startswith("W-TOPO-")]
            endpoint = candidate.get("endpoint_context", {}).get("peer_endpoint", {})
            graph_nodes = candidate.get("local_graph_context", {}).get("nodes", [])
            matches_wire = any(wire_id.lower() in request for wire_id in wire_ids)
            matches_equipment = endpoint.get("component_id", "").lower() in request if endpoint else False
            matches_function = any(node.get("functional_name", "").lower() in request for node in graph_nodes if node.get("functional_name"))
            if matches_wire or matches_equipment or matches_function:
                selected.append(candidate["candidate_id"])
        content = json.dumps({
            "action": "report" if selected else "abstain", "selected_candidate_ids": selected,
            "rationale": "Selected only candidates grounded in the available evidence.",
        })
        metadata = {
            "total_duration": 1_000_000_000, "load_duration": 0,
            "prompt_eval_count": len(user) // 4, "prompt_eval_duration": 500_000_000,
            "eval_count": 20, "eval_duration": 500_000_000, "done_reason": "stop",
        }
        return OllamaResponse(content, metadata)


def _prepare(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    package = tmp_path / "package"
    return package, prepare_topology_package(package, cases_per_type=2, seed=2207)


def _read(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_topology_package_has_three_oracle_separated_evidence_conditions(tmp_path: Path) -> None:
    package, manifest = _prepare(tmp_path)
    compact, endpoint, local = (_read(package / INPUT_FILES[name]) for name in REPRESENTATIONS)
    assert manifest["scenario_count"] == 12 and manifest["llm_calls_performed"] == 0
    assert manifest["posthoc_tuning_allowed"] is False and manifest["model_receives_oracle"] is False
    assert {row["scenario_id"] for row in compact} == {row["scenario_id"] for row in endpoint} == {row["scenario_id"] for row in local}
    assert all(len(row["change_inventory"]) == 4 for row in compact)
    assert not any("endpoint_context" in candidate for row in compact for candidate in row["change_inventory"])
    assert all("endpoint_context" in candidate for row in endpoint for candidate in row["change_inventory"])
    assert not any("local_graph_context" in candidate for row in endpoint for candidate in row["change_inventory"])
    assert all("local_graph_context" in candidate for row in local for candidate in row["change_inventory"])
    input_text = "".join((package / INPUT_FILES[name]).read_text(encoding="utf-8") for name in REPRESENTATIONS)
    assert not any(key in input_text for key in ("intent_case_type", "intended_candidate_ids", "affected_node_ids", "target_candidate_id"))
    assert set(path.name for path in package.iterdir()) == {*INPUT_FILES.values(), DESIGN_FILE, ORACLE_FILE, PACKAGE_MANIFEST}


def test_topology_prompt_preserves_compact_baseline_and_adds_declared_context(tmp_path: Path) -> None:
    package, _ = _prepare(tmp_path)
    rows = {name: _read(package / INPUT_FILES[name])[0] for name in REPRESENTATIONS}
    compact = json.loads(build_topology_prompt(rows["compact_delta"], "compact_delta"))
    endpoint = json.loads(build_topology_prompt(rows["endpoint_delta"], "endpoint_delta"))
    local = json.loads(build_topology_prompt(rows["local_graph_delta"], "local_graph_delta"))
    assert "endpoint_context" not in compact["candidate_inventory"][0]
    assert "endpoint_context" in endpoint["candidate_inventory"][0]
    assert "local_graph_context" not in endpoint["candidate_inventory"][0]
    assert "local_graph_context" in local["candidate_inventory"][0]
    assert compact["decision_rules"] == endpoint["decision_rules"] == local["decision_rules"]
    assert compact["generic_examples"] == endpoint["generic_examples"] == local["generic_examples"]


def test_compact_prediction_does_not_require_oracle_or_enriched_inputs(tmp_path: Path) -> None:
    package, _ = _prepare(tmp_path)
    hidden = [package / ORACLE_FILE, package / INPUT_FILES["endpoint_delta"], package / INPUT_FILES["local_graph_delta"]]
    contents = {path: path.read_bytes() for path in hidden}
    for path in hidden:
        path.unlink()
    predictions, client = tmp_path / "compact-only", EvidenceClient()
    manifest = run_topology_predictions(package_dir=package, output_dir=predictions, client=client)
    assert client.calls == 12 and manifest["representation"] == "compact_delta"
    prediction_text = (predictions / PREDICTION_FILE).read_text(encoding="utf-8")
    assert not any(key in prediction_text for key in ("intent_case_type", "expected_action", "intended_candidate_ids"))
    for path, content in contents.items():
        path.write_bytes(content)


def test_topology_prediction_is_resumable_oracle_free_and_scored_offline(tmp_path: Path) -> None:
    package, _ = _prepare(tmp_path)
    oracle_bytes = (package / ORACLE_FILE).read_bytes(); (package / ORACLE_FILE).unlink()
    scores = {}
    for representation in REPRESENTATIONS:
        predictions = tmp_path / f"predictions-{representation}"
        client = EvidenceClient()
        manifest = run_topology_predictions(
            model="llama3.1:8b", representation=representation, package_dir=package,
            output_dir=predictions, client=client,
        )
        assert client.calls == 12 and manifest["oracle_file_read"] is False
        assert manifest["representation"] == representation and manifest["num_ctx"] == 8192
        assert set(path.name for path in predictions.iterdir()) == {PREDICTION_FILE, PREDICTION_MANIFEST}
        run_topology_predictions(
            model="llama3.1:8b", representation=representation, package_dir=package,
            output_dir=predictions, client=client,
        )
        assert client.calls == 12
        scores[representation] = predictions
    (package / ORACLE_FILE).write_bytes(oracle_bytes)
    compact_metrics = score_topology_predictions(package, scores["compact_delta"], tmp_path / "compact-scores")
    endpoint_metrics = score_topology_predictions(package, scores["endpoint_delta"], tmp_path / "endpoint-scores")
    local_metrics = score_topology_predictions(package, scores["local_graph_delta"], tmp_path / "local-scores")
    assert compact_metrics["overall"]["candidate_exact_accuracy"] == 0.5
    assert endpoint_metrics["overall"]["candidate_exact_accuracy"] == pytest.approx(2 / 3)
    assert local_metrics["overall"]["candidate_exact_accuracy"] == 1.0
    assert endpoint_metrics["overall"]["impact_exact_accuracy"] == pytest.approx(2 / 3)
    assert local_metrics["overall"]["impact_exact_accuracy"] == 1.0
    score_manifest = json.loads((tmp_path / "endpoint-scores" / "evaluation_manifest.json").read_text(encoding="utf-8"))
    assert score_manifest["oracle_loaded_only_by_scoring_command"] is True
    assert score_manifest["prediction_file_unchanged_during_scoring"] is True


def test_topology_rejects_tampered_inputs_and_context_reuse(tmp_path: Path) -> None:
    package, _ = _prepare(tmp_path)
    predictions = tmp_path / "predictions"
    run_topology_predictions(package_dir=package, output_dir=predictions, client=EvidenceClient())
    with pytest.raises(ValueError, match="provenance mismatch"):
        run_topology_predictions(package_dir=package, output_dir=predictions, num_ctx=4096, client=EvidenceClient())
    input_path = package / INPUT_FILES["endpoint_delta"]
    input_path.write_text(input_path.read_text(encoding="utf-8") + "{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="package hash mismatch"):
        run_topology_predictions(representation="endpoint_delta", package_dir=package, output_dir=tmp_path / "tampered", client=EvidenceClient())
