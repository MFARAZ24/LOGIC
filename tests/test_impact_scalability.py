from __future__ import annotations

import hashlib
import json

import pytest

from aeroecad.impact_graph import build_version_graph, compute_version_diff
from aeroecad.impact_intent_llm import build_intent_prompt
from aeroecad.impact_scalability import generate_scalability_case, run_scalability_benchmark


def test_scalability_case_has_exact_graph_size_and_candidate_diff() -> None:
    case = generate_scalability_case(200, 4, seed=1907)
    graph = build_version_graph(case["before_design"], case["after_design"])
    semantic_diff = [
        operation
        for operation in compute_version_diff(case["before_design"], case["after_design"])
        if operation["path"] != "revision"
    ]

    assert len(graph["nodes"]) == 200
    assert graph["missing_paths"] == []
    assert len(case["change_inventory"]) == 4
    assert len(semantic_diff) == 4
    assert {operation["path"] for operation in semantic_diff} == {
        operation["path"]
        for candidate in case["change_inventory"]
        for operation in candidate["operations"]
    }


def test_prompt_size_tracks_candidate_inventory_not_design_size() -> None:
    small_inventory = generate_scalability_case(200, 2)
    large_inventory = generate_scalability_case(200, 8)
    larger_design = generate_scalability_case(400, 2)

    small_prompt = build_intent_prompt(small_inventory)
    large_prompt = build_intent_prompt(large_inventory)
    larger_design_prompt = build_intent_prompt(larger_design)

    assert len(large_prompt.encode("utf-8")) > len(small_prompt.encode("utf-8"))
    assert len(larger_design_prompt.encode("utf-8")) == len(small_prompt.encode("utf-8"))
    assert "before_design" not in small_prompt and "after_design" not in small_prompt


def test_scalability_benchmark_writes_hash_bound_zero_llm_artifacts(tmp_path) -> None:
    output = tmp_path / "scalability"
    summary = run_scalability_benchmark(
        output_dir=output,
        design_sizes=(200, 400),
        candidate_counts=(2, 4),
        fixed_design_size=200,
        fixed_candidate_count=2,
        repetitions=2,
        memory_profile=False,
    )

    assert len(summary["rows"]) == 3
    assert all(row["correctness_verified"] and row["llm_calls"] == 0 for row in summary["rows"])
    manifest = json.loads((output / "scalability_manifest.json").read_text(encoding="utf-8"))
    assert manifest["experimental_design"] == "one_factor_at_a_time"
    assert manifest["oracle_loaded"] is False
    for name, field in (
        ("scalability_results.csv", "scalability_results_csv_sha256"),
        ("scalability_results.json", "scalability_results_json_sha256"),
    ):
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == manifest[field]


def test_scalability_rejects_invalid_configuration(tmp_path) -> None:
    with pytest.raises(ValueError, match="at least 100"):
        generate_scalability_case(80, 4)
    with pytest.raises(ValueError, match="Repetitions"):
        run_scalability_benchmark(output_dir=tmp_path, design_sizes=(200,), repetitions=0)
