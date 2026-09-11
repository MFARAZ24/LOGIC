from __future__ import annotations

import copy
import csv
import gc
import hashlib
import io
import json
import os
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

from .generator import PIN_DEFINITIONS
from .impact_graph import build_version_graph, compute_version_diff, traverse_impact
from .impact_intent import resolve_candidate_roots
from .impact_intent_llm import PIPELINE_VERSION as PROMPT_VERSION
from .impact_intent_llm import build_intent_prompt

DEFAULT_OUTPUT = Path("results/impact_v19_intent_scalability")
DEFAULT_DESIGN_SIZES = (1_000, 10_000, 100_000)
DEFAULT_CANDIDATE_COUNTS = (4, 16, 64)
DEFAULT_FIXED_DESIGN_SIZE = 10_000
DEFAULT_FIXED_CANDIDATE_COUNT = 4
BENCHMARK_ID = "AEROELECBENCH-IMPACT-INTENT-SCALABILITY-1.0"
PIPELINE_VERSION = "1.9.0"
_REQUIREMENT_COUNT = 8
_VERIFICATION_COUNT = 8
_COMPONENT_TYPES = ("flight_display", "data_concentrator", "power_controller", "navigation_unit")
_ZONES = ("cockpit", "avionics_bay", "forward_fuselage", "aft_fuselage")
_GAUGES = (20, 22, 24)


def _dimensions(target_nodes: int, candidate_count: int) -> tuple[int, int]:
    if target_nodes < 100:
        raise ValueError("Each scalability design must contain at least 100 graph nodes")
    if candidate_count < 1:
        raise ValueError("Candidate counts must be positive")
    component_count = max((candidate_count + 1) // 2, target_nodes // 8)
    wire_count = target_nodes - (5 * component_count) - _REQUIREMENT_COUNT - _VERIFICATION_COUNT
    if candidate_count // 2 > wire_count:
        raise ValueError(f"{target_nodes} graph nodes cannot support {candidate_count} unique candidates")
    if wire_count < 1:
        raise ValueError(f"{target_nodes} graph nodes leave no room for wires")
    return component_count, wire_count


def generate_scalability_case(target_nodes: int, candidate_count: int, seed: int = 1907) -> dict[str, Any]:
    """Create a deterministic fictional design pair with an exact version-graph node count."""
    component_count, wire_count = _dimensions(target_nodes, candidate_count)
    components = [
        {
            "id": f"LRU-SCALE-{position:06d}",
            "type": _COMPONENT_TYPES[position % len(_COMPONENT_TYPES)],
            "part_number": f"SYN-SCALE-PN-{seed:04d}-{position:06d}",
            "zone": _ZONES[position % len(_ZONES)],
            "pins": [copy.deepcopy(pin) for pin in PIN_DEFINITIONS],
        }
        for position in range(component_count)
    ]
    requirements = [
        {
            "id": f"REQ-SCALE-{position:03d}",
            "text": f"Fictional scalability requirement {position:03d}; not for engineering use.",
        }
        for position in range(_REQUIREMENT_COUNT)
    ]
    pin_ids = tuple(pin["id"] for pin in PIN_DEFINITIONS)
    wires = []
    for position in range(wire_count):
        source_index = position % component_count
        target_index = (position * 17 + 1) % component_count
        if target_index == source_index:
            target_index = (target_index + 1) % component_count
        pin_id = pin_ids[position % len(pin_ids)]
        wires.append(
            {
                "id": f"W-SCALE-{position:07d}",
                "gauge_awg": _GAUGES[(position + seed) % len(_GAUGES)],
                "source": {"component_id": components[source_index]["id"], "pin_id": pin_id},
                "target": {"component_id": components[target_index]["id"], "pin_id": pin_id},
                "requirement_ids": [requirements[position % len(requirements)]["id"]],
            }
        )
    verification_activities = [
        {
            "id": f"TEST-SCALE-{position:03d}",
            "requirement_ids": [requirements[position]["id"]],
            "component_ids": [components[(position * component_count) // _VERIFICATION_COUNT]["id"]],
        }
        for position in range(_VERIFICATION_COUNT)
    ]
    before = {
        "design_id": f"SYN-SCALE-{target_nodes:07d}",
        "revision": "A",
        "synthetic": True,
        "notice": "Fictional scalability artifact; not approved for engineering or certification use.",
        "requirements": requirements,
        "components": components,
        "wires": wires,
        "verification_activities": verification_activities,
    }
    after = copy.deepcopy(before)
    inventory = []
    for candidate_index in range(candidate_count):
        candidate_id = f"SCALE-CAND-{candidate_index + 1:05d}"
        entity_index = candidate_index // 2
        if candidate_index % 2 == 0:
            component = after["components"][entity_index]
            old_value = component["part_number"]
            new_value = f"SYN-SCALE-REPLACEMENT-{seed:04d}-{entity_index:06d}"
            component["part_number"] = new_value
            inventory.append(
                {
                    "candidate_id": candidate_id,
                    "change_type": "component_replacement",
                    "entity_ids": [component["id"]],
                    "operations": [
                        {
                            "op": "replace",
                            "path": f"components[{entity_index}].part_number",
                            "before": old_value,
                            "after": new_value,
                        }
                    ],
                }
            )
        else:
            wire = after["wires"][entity_index]
            old_value = wire["gauge_awg"]
            new_value = next(value for value in _GAUGES if value != old_value)
            wire["gauge_awg"] = new_value
            inventory.append(
                {
                    "candidate_id": candidate_id,
                    "change_type": "wire_gauge_revision",
                    "entity_ids": [wire["id"]],
                    "operations": [
                        {
                            "op": "replace",
                            "path": f"wires[{entity_index}].gauge_awg",
                            "before": old_value,
                            "after": new_value,
                        }
                    ],
                }
            )
    after["revision"] = "B"
    return {
        "scenario_id": f"SCALE-N{target_nodes:07d}-C{candidate_count:03d}",
        "before_design": before,
        "after_design": after,
        "change_inventory": inventory,
        "engineering_change_request": {
            "text": "Assess all specifically listed authorized revision candidates and their downstream consequences.",
            "max_depth": 3,
        },
    }


def _execute_pipeline(case: dict[str, Any], max_depth: int) -> dict[str, Any]:
    start = time.perf_counter_ns()
    observed_diff = compute_version_diff(case["before_design"], case["after_design"])
    diff_ns = time.perf_counter_ns() - start

    start = time.perf_counter_ns()
    prompt = build_intent_prompt(case)
    prompt_ns = time.perf_counter_ns() - start

    start = time.perf_counter_ns()
    graph = build_version_graph(case["before_design"], case["after_design"])
    graph_ns = time.perf_counter_ns() - start

    candidate_ids = [candidate["candidate_id"] for candidate in case["change_inventory"]]
    start = time.perf_counter_ns()
    roots = resolve_candidate_roots(
        case["before_design"], case["after_design"], case["change_inventory"], candidate_ids
    )
    roots_ns = time.perf_counter_ns() - start

    start = time.perf_counter_ns()
    affected, paths = traverse_impact(graph, roots, max_depth)
    traversal_ns = time.perf_counter_ns() - start
    semantic_diff = [operation for operation in observed_diff if operation["path"] != "revision"]
    timings = {
        "diff_ms": diff_ns / 1_000_000,
        "prompt_build_ms": prompt_ns / 1_000_000,
        "graph_build_ms": graph_ns / 1_000_000,
        "root_resolution_ms": roots_ns / 1_000_000,
        "impact_traversal_ms": traversal_ns / 1_000_000,
    }
    timings["pipeline_total_ms"] = sum(timings.values())
    return {
        "timings": timings,
        "graph_nodes": len(graph["nodes"]),
        "graph_edges": len(graph["edges"]),
        "missing_paths": list(graph["missing_paths"]),
        "semantic_diff_operations": len(semantic_diff),
        "resolved_roots": len(roots),
        "affected_nodes": len(affected),
        "impact_paths": len(paths),
        "prompt_characters": len(prompt),
        "prompt_utf8_bytes": len(prompt.encode("utf-8")),
    }


def _configuration_pairs(
    design_sizes: tuple[int, ...],
    candidate_counts: tuple[int, ...],
    fixed_design_size: int,
    fixed_candidate_count: int,
    full_factorial: bool,
) -> list[tuple[int, int]]:
    if not design_sizes or not candidate_counts:
        raise ValueError("At least one design size and candidate count are required")
    if full_factorial:
        pairs = {(size, count) for size in design_sizes for count in candidate_counts}
    else:
        pairs = {(size, fixed_candidate_count) for size in design_sizes}
        pairs.update((fixed_design_size, count) for count in candidate_counts)
    return sorted(pairs)


def _peak_memory_mb(target_nodes: int, candidate_count: int, seed: int, max_depth: int) -> float:
    gc.collect()
    tracemalloc.start()
    try:
        case = generate_scalability_case(target_nodes, candidate_count, seed)
        _execute_pipeline(case, max_depth)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak / (1024 * 1024)


def _write_text(path: Path, text: str) -> None:
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_scalability_benchmark(
    output_dir: str | Path = DEFAULT_OUTPUT,
    design_sizes: tuple[int, ...] = DEFAULT_DESIGN_SIZES,
    candidate_counts: tuple[int, ...] = DEFAULT_CANDIDATE_COUNTS,
    fixed_design_size: int = DEFAULT_FIXED_DESIGN_SIZE,
    fixed_candidate_count: int = DEFAULT_FIXED_CANDIDATE_COUNT,
    repetitions: int = 3,
    max_depth: int = 3,
    seed: int = 1907,
    memory_profile: bool = True,
    full_factorial: bool = False,
) -> dict[str, Any]:
    if repetitions < 1:
        raise ValueError("Repetitions must be positive")
    if max_depth < 0:
        raise ValueError("Maximum traversal depth cannot be negative")
    pairs = _configuration_pairs(
        tuple(design_sizes), tuple(candidate_counts), fixed_design_size, fixed_candidate_count, full_factorial
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for configuration_index, (target_nodes, candidate_count) in enumerate(pairs, start=1):
        print(
            f"[intent-scalability] configuration {configuration_index}/{len(pairs)} "
            f"nodes={target_nodes} candidates={candidate_count}",
            flush=True,
        )
        start = time.perf_counter_ns()
        case = generate_scalability_case(target_nodes, candidate_count, seed)
        generation_ms = (time.perf_counter_ns() - start) / 1_000_000
        runs = []
        for repetition in range(1, repetitions + 1):
            gc.collect()
            measured = _execute_pipeline(case, max_depth)
            runs.append(measured)
            print(
                f"[intent-scalability] nodes={target_nodes} candidates={candidate_count} "
                f"repeat={repetition}/{repetitions} total={measured['timings']['pipeline_total_ms']:.1f} ms",
                flush=True,
            )
        reference = runs[0]
        invariant_fields = (
            "graph_nodes",
            "graph_edges",
            "missing_paths",
            "semantic_diff_operations",
            "resolved_roots",
            "affected_nodes",
            "impact_paths",
            "prompt_characters",
            "prompt_utf8_bytes",
        )
        if any(any(run[field] != reference[field] for field in invariant_fields) for run in runs[1:]):
            raise RuntimeError("Scalability repetitions produced inconsistent deterministic outputs")
        if reference["graph_nodes"] != target_nodes:
            raise RuntimeError(
                f"Expected exactly {target_nodes} graph nodes; observed {reference['graph_nodes']}"
            )
        correctness_verified = (
            not reference["missing_paths"]
            and reference["semantic_diff_operations"] == candidate_count
            and reference["resolved_roots"] == candidate_count
        )
        if not correctness_verified:
            raise RuntimeError("Scalability correctness invariant failed")
        timing_names = tuple(reference["timings"])
        row: dict[str, Any] = {
            "configuration_id": case["scenario_id"],
            "target_graph_nodes": target_nodes,
            "candidate_count": candidate_count,
            "component_count": len(case["before_design"]["components"]),
            "wire_count": len(case["before_design"]["wires"]),
            "requirement_count": len(case["before_design"]["requirements"]),
            "verification_count": len(case["before_design"]["verification_activities"]),
            "graph_nodes": reference["graph_nodes"],
            "graph_edges": reference["graph_edges"],
            "semantic_diff_operations": reference["semantic_diff_operations"],
            "resolved_roots": reference["resolved_roots"],
            "affected_nodes": reference["affected_nodes"],
            "impact_paths": reference["impact_paths"],
            "prompt_characters": reference["prompt_characters"],
            "prompt_utf8_bytes": reference["prompt_utf8_bytes"],
            "generation_ms": round(generation_ms, 6),
            "python_peak_traced_memory_mb": (
                round(_peak_memory_mb(target_nodes, candidate_count, seed, max_depth), 6)
                if memory_profile
                else None
            ),
            "correctness_verified": correctness_verified,
            "llm_calls": 0,
        }
        for timing_name in timing_names:
            values = [run["timings"][timing_name] for run in runs]
            row[f"{timing_name}_median"] = round(statistics.median(values), 6)
            row[f"{timing_name}_min"] = round(min(values), 6)
            row[f"{timing_name}_max"] = round(max(values), 6)
        rows.append(row)
        del case, runs
        gc.collect()

    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    csv_path = output / "scalability_results.csv"
    _write_text(csv_path, csv_buffer.getvalue())

    results = {
        "benchmark_id": BENCHMARK_ID,
        "pipeline_version": PIPELINE_VERSION,
        "configuration_count": len(rows),
        "repetitions": repetitions,
        "max_depth": max_depth,
        "rows": rows,
    }
    results_path = output / "scalability_results.json"
    _write_text(results_path, json.dumps(results, indent=2) + "\n")
    manifest = {
        "benchmark_id": BENCHMARK_ID,
        "pipeline_version": PIPELINE_VERSION,
        "intent_prompt_version": PROMPT_VERSION,
        "dataset_kind": "fictional_synthetic",
        "experimental_design": "full_factorial" if full_factorial else "one_factor_at_a_time",
        "design_sizes": list(design_sizes),
        "candidate_counts": list(candidate_counts),
        "fixed_design_size": fixed_design_size,
        "fixed_candidate_count": fixed_candidate_count,
        "configuration_count": len(rows),
        "repetitions": repetitions,
        "max_depth": max_depth,
        "seed": seed,
        "memory_measurement": (
            "peak Python-traced allocations for generation plus one complete pipeline pass"
            if memory_profile
            else "disabled"
        ),
        "timing_measurement": "wall-clock perf_counter; generation excluded from pipeline_total_ms",
        "prompt_size_measurement": "UTF-8 bytes and Unicode characters; no tokenizer estimate",
        "llm_calls_performed": 0,
        "oracle_loaded": False,
        "existing_heldout_predictions_modified": False,
        "production_modifications_allowed": False,
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
        },
        "scalability_results_csv_sha256": _sha256(csv_path),
        "scalability_results_json_sha256": _sha256(results_path),
    }
    manifest_path = output / "scalability_manifest.json"
    _write_text(manifest_path, json.dumps(manifest, indent=2) + "\n")
    return {"manifest": manifest, "rows": rows}
