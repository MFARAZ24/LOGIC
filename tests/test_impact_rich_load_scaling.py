from __future__ import annotations

import json
from pathlib import Path

import pytest

from aeroecad.impact_rich_load_scaling import (
    INPUT_FILES,
    PREDICTION_FILE,
    REPRESENTATIONS,
    _read_jsonl,
    audit_rich_load_prompts,
    build_rich_load_prompt,
    prepare_rich_load_scaling_package,
    run_rich_load_predictions,
    score_rich_load_predictions,
)
from aeroecad.ollama import OllamaResponse


class _FakeClient:
    def ensure_models(self, requested: list[str]) -> list[str]:
        return requested

    def chat(self, model: str, system: str, user: str, **_: object) -> OllamaResponse:
        payload = json.loads(user)
        candidate_id = payload["candidate_inventory"][0]["candidate_id"]
        content = json.dumps({
            "action": "report",
            "selected_candidate_ids": [candidate_id],
            "rationale": "Deterministic test response.",
        })
        return OllamaResponse(content, {
            "total_duration": 10_000_000,
            "load_duration": 1_000_000,
            "prompt_eval_count": 500,
            "prompt_eval_duration": 4_000_000,
            "eval_count": 20,
            "eval_duration": 5_000_000,
            "done_reason": "stop",
        })


def _package(tmp_path: Path, counts: tuple[int, ...] = (4, 8)) -> Path:
    package = tmp_path / "package"
    prepare_rich_load_scaling_package(
        package, graph_nodes=1_000, candidate_counts=counts,
        trials_per_count=2, seed=2409, max_depth=3,
    )
    return package


def test_package_has_paired_oracle_free_representations(tmp_path: Path) -> None:
    package = _package(tmp_path)
    manifest = json.loads((package / "package_manifest.json").read_text())
    assert manifest["representations"] == list(REPRESENTATIONS)
    assert manifest["llm_calls_performed"] == 0
    compact = _read_jsonl(package / INPUT_FILES["compact_delta"])
    rich = _read_jsonl(package / INPUT_FILES["rich_local_graph_delta"])
    assert [row["scenario_id"] for row in compact] == [row["scenario_id"] for row in rich]
    for compact_row, rich_row in zip(compact, rich, strict=True):
        assert compact_row["engineering_change_request"] == rich_row["engineering_change_request"]
        assert [item["candidate_id"] for item in compact_row["change_inventory"]] == [
            item["candidate_id"] for item in rich_row["change_inventory"]
        ]
        assert "semantic_context" not in compact_row["change_inventory"][0]
        assert "semantic_context" in rich_row["change_inventory"][0]
    model_text = "\n".join((package / INPUT_FILES[name]).read_text() for name in REPRESENTATIONS)
    for forbidden in ("intended_candidate_ids", "expected_action", "target_position", "impact_paths"):
        assert forbidden not in model_text


def test_prompt_audit_is_zero_call_and_rich_prompt_is_larger(tmp_path: Path) -> None:
    package = _package(tmp_path)
    compact = audit_rich_load_prompts(package, tmp_path / "compact", "compact_delta")
    rich = audit_rich_load_prompts(package, tmp_path / "rich", "rich_local_graph_delta")
    assert compact["llm_calls"] == rich["llm_calls"] == 0
    assert compact["oracle_file_read"] is rich["oracle_file_read"] is False
    assert rich["by_candidate_count"][-1]["max_prompt_utf8_bytes"] > compact["by_candidate_count"][-1]["max_prompt_utf8_bytes"]
    assert rich["all_fit_context"] is True


def test_rich_prompt_preserves_metadata_while_compact_does_not(tmp_path: Path) -> None:
    package = _package(tmp_path, (4,))
    compact_row = _read_jsonl(package / INPUT_FILES["compact_delta"])[0]
    rich_row = _read_jsonl(package / INPUT_FILES["rich_local_graph_delta"])[0]
    compact_prompt = json.loads(build_rich_load_prompt(compact_row, "compact_delta"))
    rich_prompt = json.loads(build_rich_load_prompt(rich_row, "rich_local_graph_delta"))
    assert "semantic_context" not in compact_prompt["candidate_inventory"][0]
    context = rich_prompt["candidate_inventory"][0]["semantic_context"]
    assert {"entity", "changed_values", "endpoints", "local_relations"} <= set(context)


def test_prediction_and_offline_scoring_are_hash_bound(tmp_path: Path) -> None:
    package = _package(tmp_path, (4,))
    prediction_dir = tmp_path / "predictions"
    score_dir = tmp_path / "scores"
    manifest = run_rich_load_predictions(
        model="test:7b", representation="rich_local_graph_delta",
        package_dir=package, output_dir=prediction_dir, num_ctx=32_768,
        client=_FakeClient(),
    )
    assert manifest["prediction_complete"] is True
    assert manifest["oracle_file_read"] is False
    assert len(_read_jsonl(prediction_dir / PREDICTION_FILE)) == 2
    metrics = score_rich_load_predictions(package, prediction_dir, score_dir)
    assert metrics["scenario_count"] == 2
    assert metrics["representation"] == "rich_local_graph_delta"
    prediction_path = prediction_dir / PREDICTION_FILE
    prediction_path.write_text(prediction_path.read_text() + "{}\n")
    with pytest.raises(ValueError, match="identity or hash"):
        score_rich_load_predictions(package, prediction_dir, tmp_path / "tampered")
