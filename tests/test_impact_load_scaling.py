from __future__ import annotations

import json
from pathlib import Path

import pytest

from aeroecad.impact_load_scaling import (
    DESIGN_FILE,
    INPUT_FILE,
    ORACLE_FILE,
    PACKAGE_MANIFEST,
    PREDICTION_FILE,
    PREDICTION_MANIFEST,
    prepare_load_scaling_package,
    run_load_scaling_predictions,
    score_load_scaling_predictions,
)
from aeroecad.ollama import OllamaClient, OllamaResponse


class GroundedLoadClient:
    def __init__(self) -> None:
        self.calls = 0
        self.contexts: list[int | None] = []

    def ensure_models(self, requested: list[str]) -> list[str]:
        return requested

    def chat(self, model: str, system: str, user: str, **kwargs: object) -> OllamaResponse:
        self.calls += 1
        self.contexts.append(kwargs.get("num_ctx") if isinstance(kwargs.get("num_ctx"), int) else None)
        payload = json.loads(user)
        request = payload["engineering_change_request"]
        selected = []
        for candidate in payload["candidate_inventory"]:
            change = candidate["changes"][0]
            values = [*candidate["entity_ids"], str(change["before"]), str(change["after"])]
            if all(value in request for value in values):
                selected.append(candidate["candidate_id"])
        content = json.dumps({
            "action": "report" if selected else "abstain",
            "selected_candidate_ids": selected,
            "rationale": "Matched the explicit entity and before/after values.",
        })
        metadata = {
            "total_duration": 1_000_000_000, "load_duration": 0,
            "prompt_eval_count": len(user) // 4, "prompt_eval_duration": 500_000_000,
            "eval_count": 20, "eval_duration": 500_000_000, "done_reason": "stop",
        }
        return OllamaResponse(content, metadata)


def _prepare(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    package = tmp_path / "package"
    manifest = prepare_load_scaling_package(
        package, graph_nodes=200, candidate_counts=(4, 8), trials_per_count=2, seed=2007
    )
    return package, manifest


def test_load_package_is_balanced_hash_bound_and_oracle_separated(tmp_path: Path) -> None:
    package, manifest = _prepare(tmp_path)
    inputs = [json.loads(line) for line in (package / INPUT_FILE).read_text(encoding="utf-8").splitlines()]
    oracles = [json.loads(line) for line in (package / ORACLE_FILE).read_text(encoding="utf-8").splitlines()]
    input_text = (package / INPUT_FILE).read_text(encoding="utf-8") + (package / DESIGN_FILE).read_text(encoding="utf-8")

    assert manifest["scenario_count"] == 4 and manifest["llm_calls_performed"] == 0
    assert manifest["model_receives_full_design"] is False and manifest["posthoc_tuning_allowed"] is False
    assert {row["candidate_count"] for row in oracles} == {4, 8}
    assert sorted(row["target_position"] for row in oracles if row["candidate_count"] == 4) == [0, 3]
    assert all(len(row["change_inventory"]) in {4, 8} for row in inputs)
    assert not any(key in input_text for key in ("target_candidate_id", "target_position", "intended_candidate_ids"))
    assert set(path.name for path in package.iterdir()) == {INPUT_FILE, DESIGN_FILE, ORACLE_FILE, PACKAGE_MANIFEST}


def test_load_prediction_runs_without_oracle_resumes_and_scores_offline(tmp_path: Path) -> None:
    package, _ = _prepare(tmp_path)
    predictions, scores = tmp_path / "predictions", tmp_path / "scores"
    oracle_bytes = (package / ORACLE_FILE).read_bytes(); (package / ORACLE_FILE).unlink()
    client = GroundedLoadClient()
    manifest = run_load_scaling_predictions(
        model="llama3.1:8b", package_dir=package, output_dir=predictions, client=client
    )
    assert client.calls == 4 and manifest["llm_call_count"] == 4
    assert client.contexts == [8192] * 4 and manifest["num_ctx"] == 8192
    assert manifest["oracle_file_read"] is False and manifest["metrics_generated"] is False
    assert set(path.name for path in predictions.iterdir()) == {PREDICTION_FILE, PREDICTION_MANIFEST}
    run_load_scaling_predictions(model="llama3.1:8b", package_dir=package, output_dir=predictions, client=client)
    assert client.calls == 4
    (package / ORACLE_FILE).write_bytes(oracle_bytes)
    metrics = score_load_scaling_predictions(package, predictions, scores)
    assert metrics["overall"]["candidate_exact_accuracy"] == 1.0
    assert metrics["overall"]["root_exact_accuracy"] == 1.0
    assert metrics["overall"]["median_prompt_tokens"] is not None
    score_manifest = json.loads((scores / "evaluation_manifest.json").read_text(encoding="utf-8"))
    assert score_manifest["oracle_loaded_only_by_scoring_command"] is True
    assert score_manifest["prediction_file_unchanged_during_scoring"] is True
    assert score_manifest["num_ctx"] == 8192


def test_load_context_is_provenance_bound(tmp_path: Path) -> None:
    package, _ = _prepare(tmp_path)
    predictions = tmp_path / "predictions"
    run_load_scaling_predictions(package_dir=package, output_dir=predictions, num_ctx=8192, client=GroundedLoadClient())
    with pytest.raises(ValueError, match="provenance mismatch"):
        run_load_scaling_predictions(package_dir=package, output_dir=predictions, num_ctx=4096, client=GroundedLoadClient())


def test_ollama_client_sends_explicit_context() -> None:
    class CapturingClient(OllamaClient):
        def __init__(self) -> None:
            self.payload: dict[str, object] | None = None

        def _request(self, path: str, payload: dict[str, object] | None = None) -> dict[str, object]:
            self.payload = payload
            return {"message": {"content": "{}"}}

    client = CapturingClient()
    client.chat("model", "system", "user", num_ctx=8192)
    assert client.payload is not None
    assert client.payload["options"]["num_ctx"] == 8192  # type: ignore[index]


def test_load_scaling_rejects_tampered_inputs_and_predictions(tmp_path: Path) -> None:
    package, _ = _prepare(tmp_path)
    predictions = tmp_path / "predictions"
    input_path = package / INPUT_FILE
    input_path.write_text(input_path.read_text(encoding="utf-8") + "{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="package hash mismatch"):
        run_load_scaling_predictions(package_dir=package, output_dir=predictions, client=GroundedLoadClient())
    package, _ = _prepare(tmp_path)
    run_load_scaling_predictions(package_dir=package, output_dir=predictions, client=GroundedLoadClient())
    record_path = predictions / PREDICTION_FILE
    record_path.write_text(record_path.read_text(encoding="utf-8") + "{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="prediction identity or hash mismatch"):
        score_load_scaling_predictions(package, predictions, tmp_path / "scores")
