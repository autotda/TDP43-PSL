from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


RUNS = (
    {"run_id": "baseline_panel_full", "run_scope": "full_length", "region_start": 1, "region_end": 414},
    {"run_id": "baseline_panel_ctd", "run_scope": "residues_267_414", "region_start": 267, "region_end": 414},
)
SCORE_COMPONENTS = (
    ("lambda2", 0.35),
    ("max_eigenvalue", 0.25),
    ("long_range_fraction", 0.15),
    ("edge_weight_mean", 0.15),
    ("ctd_affinity_fraction", 0.10),
)


def as_float(value: str | int | float | None) -> float:
    if value in (None, ""):
        return 0.0
    return float(value)


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def format_float(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def has_edge_type(edge_types: str, token: str) -> bool:
    return token in (edge_types or "").split("|")


def relative_delta(value: float, baseline: float) -> float:
    scale = max(abs(baseline), 1e-6)
    return (value - baseline) / scale


def build_graph_metrics(node_positions: list[int], edge_rows: list[dict[str, str]]) -> dict[str, float]:
    index_by_position = {position: index for index, position in enumerate(node_positions)}
    node_count = len(node_positions)
    adjacency = np.zeros((node_count, node_count), dtype=float)
    sequence_separations: list[float] = []
    edge_weights: list[float] = []
    ctd_affinity_count = 0
    panel_context_count = 0
    long_range_count = 0

    for edge in edge_rows:
        source = int(edge["source_residue_index"])
        target = int(edge["target_residue_index"])
        weight = as_float(edge["edge_weight"])
        source_index = index_by_position[source]
        target_index = index_by_position[target]
        adjacency[source_index, target_index] = weight
        adjacency[target_index, source_index] = weight
        sequence_separation = abs(target - source)
        sequence_separations.append(sequence_separation)
        edge_weights.append(weight)
        if sequence_separation >= 9:
            long_range_count += 1
        if has_edge_type(edge["edge_types"], "ctd_affinity"):
            ctd_affinity_count += 1
        if has_edge_type(edge["edge_types"], "panel_context"):
            panel_context_count += 1

    degrees = adjacency.sum(axis=1)
    laplacian = np.diag(degrees) - adjacency
    eigenvalues = np.linalg.eigvalsh(laplacian)
    eigenvalues = np.sort(np.real(eigenvalues))
    positive_eigenvalues = [value for value in eigenvalues if value > 1e-9]
    lambda2 = positive_eigenvalues[0] if positive_eigenvalues else 0.0
    max_eigenvalue = float(eigenvalues[-1]) if len(eigenvalues) else 0.0
    spectral_trace = float(np.trace(laplacian))
    spectral_energy = float(np.square(eigenvalues).sum())
    graph_density = (2.0 * len(edge_rows)) / (node_count * (node_count - 1)) if node_count > 1 else 0.0
    edge_weight_mean = statistics.fmean(edge_weights) if edge_weights else 0.0
    edge_weight_std = statistics.pstdev(edge_weights) if len(edge_weights) > 1 else 0.0
    degree_mean = statistics.fmean(degrees) if len(degrees) else 0.0
    degree_std = statistics.pstdev(degrees) if len(degrees) > 1 else 0.0
    mean_sequence_separation = statistics.fmean(sequence_separations) if sequence_separations else 0.0
    long_range_fraction = long_range_count / len(edge_rows) if edge_rows else 0.0
    ctd_affinity_fraction = ctd_affinity_count / len(edge_rows) if edge_rows else 0.0
    panel_context_fraction = panel_context_count / len(edge_rows) if edge_rows else 0.0
    spectral_gap_ratio = lambda2 / max(max_eigenvalue, 1e-9)

    return {
        "node_count": float(node_count),
        "edge_count": float(len(edge_rows)),
        "graph_density": graph_density,
        "edge_weight_mean": edge_weight_mean,
        "edge_weight_std": edge_weight_std,
        "degree_mean": degree_mean,
        "degree_std": degree_std,
        "mean_sequence_separation": mean_sequence_separation,
        "long_range_fraction": long_range_fraction,
        "ctd_affinity_fraction": ctd_affinity_fraction,
        "panel_context_fraction": panel_context_fraction,
        "lambda2": lambda2,
        "max_eigenvalue": max_eigenvalue,
        "spectral_gap_ratio": spectral_gap_ratio,
        "spectral_trace": spectral_trace,
        "spectral_energy": spectral_energy,
    }


def build_feature_rows(
    node_rows: list[dict[str, str]],
    edge_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    node_rows_by_construct: dict[str, list[dict[str, str]]] = defaultdict(list)
    for node in node_rows:
        node_rows_by_construct[node["construct_id"]].append(node)

    edge_rows_by_construct: dict[str, list[dict[str, str]]] = defaultdict(list)
    for edge in edge_rows:
        edge_rows_by_construct[edge["construct_id"]].append(edge)

    feature_rows: list[dict[str, Any]] = []
    for run in RUNS:
        region_start = run["region_start"]
        region_end = run["region_end"]
        for construct_id, construct_nodes in sorted(node_rows_by_construct.items()):
            run_nodes = [
                node
                for node in construct_nodes
                if region_start <= int(node["residue_index"]) <= region_end
            ]
            run_edges = [
                edge
                for edge in edge_rows_by_construct[construct_id]
                if region_start <= int(edge["source_residue_index"]) <= region_end
                and region_start <= int(edge["target_residue_index"]) <= region_end
            ]
            node_positions = sorted(int(node["residue_index"]) for node in run_nodes)
            metrics = build_graph_metrics(node_positions, run_edges)
            base = run_nodes[0]
            feature_rows.append(
                {
                    "run_id": run["run_id"],
                    "run_scope": run["run_scope"],
                    "construct_id": construct_id,
                    "variant_notation": base["variant_notation"],
                    "panel_role": base["panel_role"],
                    "region_start": region_start if run["run_scope"] != "full_length" else "",
                    "region_end": region_end if run["run_scope"] != "full_length" else "",
                    **{key: format_float(value) for key, value in metrics.items()},
                }
            )
    return feature_rows


def build_score_rows(feature_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in feature_rows:
        grouped[row["run_id"]].append(row)

    score_rows: list[dict[str, Any]] = []
    for run_id, rows in sorted(grouped.items()):
        wt_row = next(row for row in rows if row["construct_id"] == "WT")
        for row in sorted(rows, key=lambda item: item["construct_id"]):
            component_texts: list[str] = []
            weighted_sum = 0.0
            weight_total = 0.0
            for column, weight in SCORE_COMPONENTS:
                delta = relative_delta(as_float(row[column]), as_float(wt_row[column]))
                weighted_sum += weight * delta
                weight_total += weight
                component_texts.append(f"{column}:{delta:.4f}")
            raw_score = weighted_sum / weight_total if weight_total else 0.0
            scaled_score = clamp(50.0 + 25.0 * raw_score, 0.0, 100.0)
            score_rows.append(
                {
                    "run_id": run_id,
                    "run_scope": row["run_scope"],
                    "construct_id": row["construct_id"],
                    "variant_notation": row["variant_notation"],
                    "panel_role": row["panel_role"],
                    "region_start": row["region_start"],
                    "region_end": row["region_end"],
                    "node_count": row["node_count"],
                    "edge_count": row["edge_count"],
                    "run_count": "1",
                    "baseline_delta_vs_wt": format_float(raw_score),
                    "baseline_score_0_100": format_float(scaled_score, 2),
                    "lambda2_delta": format_float(relative_delta(as_float(row["lambda2"]), as_float(wt_row["lambda2"]))),
                    "max_eigenvalue_delta": format_float(relative_delta(as_float(row["max_eigenvalue"]), as_float(wt_row["max_eigenvalue"]))),
                    "long_range_fraction_delta": format_float(relative_delta(as_float(row["long_range_fraction"]), as_float(wt_row["long_range_fraction"]))),
                    "edge_weight_mean_delta": format_float(relative_delta(as_float(row["edge_weight_mean"]), as_float(wt_row["edge_weight_mean"]))),
                    "ctd_affinity_fraction_delta": format_float(relative_delta(as_float(row["ctd_affinity_fraction"]), as_float(wt_row["ctd_affinity_fraction"]))),
                    "score_components": " | ".join(component_texts),
                }
            )

    run_specific_rows = list(score_rows)
    grouped_by_construct: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in run_specific_rows:
        grouped_by_construct[row["construct_id"]].append(row)

    for construct_id, rows in sorted(grouped_by_construct.items()):
        base = rows[0]
        mean_delta = statistics.fmean(as_float(row["baseline_delta_vs_wt"]) for row in rows)
        mean_score = clamp(50.0 + 25.0 * mean_delta, 0.0, 100.0)
        score_rows.append(
            {
                "run_id": "all_runs_mean",
                "run_scope": "multi_run",
                "construct_id": construct_id,
                "variant_notation": base["variant_notation"],
                "panel_role": base["panel_role"],
                "region_start": "",
                "region_end": "",
                "node_count": "",
                "edge_count": "",
                "run_count": str(len(rows)),
                "baseline_delta_vs_wt": format_float(mean_delta),
                "baseline_score_0_100": format_float(mean_score, 2),
                "lambda2_delta": format_float(statistics.fmean(as_float(row["lambda2_delta"]) for row in rows)),
                "max_eigenvalue_delta": format_float(statistics.fmean(as_float(row["max_eigenvalue_delta"]) for row in rows)),
                "long_range_fraction_delta": format_float(statistics.fmean(as_float(row["long_range_fraction_delta"]) for row in rows)),
                "edge_weight_mean_delta": format_float(statistics.fmean(as_float(row["edge_weight_mean_delta"]) for row in rows)),
                "ctd_affinity_fraction_delta": format_float(statistics.fmean(as_float(row["ctd_affinity_fraction_delta"]) for row in rows)),
                "score_components": " | ".join(f"{row['run_id']}:{row['baseline_delta_vs_wt']}" for row in rows),
            }
        )

    return score_rows
