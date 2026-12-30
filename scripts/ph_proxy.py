from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import gudhi


RUNS = (
    {"run_id": "ph_panel_full", "run_scope": "full_length", "region_start": 1, "region_end": 414},
    {"run_id": "ph_panel_ctd", "run_scope": "residues_267_414", "region_start": 267, "region_end": 414},
)
SCORE_COMPONENTS = (
    ("h1_total_persistence", 0.35),
    ("h1_max_lifetime", 0.25),
    ("h1_infinite_count", 0.20),
    ("h0_total_persistence", 0.10),
    ("h0_max_lifetime", 0.10),
)


def as_float(value: str | int | float | None) -> float:
    if value in (None, ""):
        return 0.0
    return float(value)


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def format_float(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def relative_delta(value: float, baseline: float) -> float:
    scale = max(abs(baseline), 1e-6)
    return (value - baseline) / scale


def finite_lifetimes(intervals: list[list[float]]) -> list[float]:
    lifetimes: list[float] = []
    for birth, death in intervals:
        if math.isfinite(death):
            lifetimes.append(float(death - birth))
    return lifetimes


def persistence_entropy(lifetimes: list[float]) -> float:
    if len(lifetimes) <= 1:
        return 0.0
    total = sum(lifetimes)
    if total <= 0:
        return 0.0
    probabilities = [lifetime / total for lifetime in lifetimes if lifetime > 0]
    if len(probabilities) <= 1:
        return 0.0
    entropy = -sum(probability * math.log(probability) for probability in probabilities)
    return entropy / math.log(len(probabilities))


def build_triangle_list(
    node_positions: list[int],
    edge_filtrations: dict[tuple[int, int], float],
) -> list[tuple[int, int, int, float]]:
    adjacency: dict[int, set[int]] = {position: set() for position in node_positions}
    for source, target in edge_filtrations:
        adjacency[source].add(target)
        adjacency[target].add(source)

    triangles: list[tuple[int, int, int, float]] = []
    ordered_nodes = sorted(node_positions)
    for source in ordered_nodes:
        higher_neighbors = sorted(neighbor for neighbor in adjacency[source] if neighbor > source)
        for index, target in enumerate(higher_neighbors):
            candidate_neighbors = adjacency[target]
            for third in higher_neighbors[index + 1 :]:
                if third in candidate_neighbors:
                    triangles.append(
                        (
                            source,
                            target,
                            third,
                            max(
                                edge_filtrations[(min(source, target), max(source, target))],
                                edge_filtrations[(min(source, third), max(source, third))],
                                edge_filtrations[(min(target, third), max(target, third))],
                            ),
                        )
                    )
    return triangles


def build_simplex_tree(
    node_positions: list[int],
    edge_rows: list[dict[str, str]],
) -> tuple[gudhi.SimplexTree, int, float]:
    simplex_tree = gudhi.SimplexTree()
    edge_filtrations: dict[tuple[int, int], float] = {}

    for position in node_positions:
        simplex_tree.insert([position], filtration=0.0)

    for edge in edge_rows:
        source = int(edge["source_residue_index"])
        target = int(edge["target_residue_index"])
        filtration = as_float(edge["filtration_value"])
        key = (min(source, target), max(source, target))
        edge_filtrations[key] = filtration
        simplex_tree.insert([source, target], filtration=filtration)

    triangles = build_triangle_list(node_positions, edge_filtrations)
    for source, target, third, filtration in triangles:
        simplex_tree.insert([source, target, third], filtration=filtration)

    simplex_tree.make_filtration_non_decreasing()
    max_filtration = max((filtration for _, filtration in simplex_tree.get_filtration()), default=0.0)
    return simplex_tree, len(triangles), max_filtration


def build_persistence_metrics(node_positions: list[int], edge_rows: list[dict[str, str]]) -> dict[str, float]:
    simplex_tree, triangle_count, max_filtration = build_simplex_tree(node_positions, edge_rows)
    simplex_tree.persistence()
    h0_intervals = simplex_tree.persistence_intervals_in_dimension(0).tolist()
    h1_intervals = simplex_tree.persistence_intervals_in_dimension(1).tolist()

    h0_lifetimes = finite_lifetimes(h0_intervals)
    h1_lifetimes = finite_lifetimes(h1_intervals)
    h1_infinite_count = sum(1 for _, death in h1_intervals if not math.isfinite(death))
    h0_total_persistence = sum(h0_lifetimes)
    h1_total_persistence = sum(h1_lifetimes)
    h0_max_lifetime = max(h0_lifetimes) if h0_lifetimes else 0.0
    h1_max_lifetime = max(h1_lifetimes) if h1_lifetimes else 0.0
    h0_mean_lifetime = statistics.fmean(h0_lifetimes) if h0_lifetimes else 0.0
    h1_mean_lifetime = statistics.fmean(h1_lifetimes) if h1_lifetimes else 0.0
    h0_entropy = persistence_entropy(h0_lifetimes)
    h1_entropy = persistence_entropy(h1_lifetimes)
    h1_birth_mean = statistics.fmean(interval[0] for interval in h1_intervals) if h1_intervals else 0.0

    return {
        "node_count": float(len(node_positions)),
        "edge_count": float(len(edge_rows)),
        "triangle_count": float(triangle_count),
        "max_filtration": max_filtration,
        "h0_finite_count": float(len(h0_lifetimes)),
        "h0_total_persistence": h0_total_persistence,
        "h0_max_lifetime": h0_max_lifetime,
        "h0_mean_lifetime": h0_mean_lifetime,
        "h0_entropy": h0_entropy,
        "h1_finite_count": float(len(h1_lifetimes)),
        "h1_infinite_count": float(h1_infinite_count),
        "h1_total_persistence": h1_total_persistence,
        "h1_max_lifetime": h1_max_lifetime,
        "h1_mean_lifetime": h1_mean_lifetime,
        "h1_entropy": h1_entropy,
        "h1_birth_mean": h1_birth_mean,
    }


def build_feature_rows(node_rows: list[dict[str, str]], edge_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    node_rows_by_construct: dict[str, list[dict[str, str]]] = defaultdict(list)
    edge_rows_by_construct: dict[str, list[dict[str, str]]] = defaultdict(list)
    for node in node_rows:
        node_rows_by_construct[node["construct_id"]].append(node)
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
            metrics = build_persistence_metrics(node_positions, run_edges)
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
                    "ph_delta_vs_wt": format_float(raw_score),
                    "ph_score_0_100": format_float(scaled_score, 2),
                    "h1_total_persistence_delta": format_float(relative_delta(as_float(row["h1_total_persistence"]), as_float(wt_row["h1_total_persistence"]))),
                    "h1_max_lifetime_delta": format_float(relative_delta(as_float(row["h1_max_lifetime"]), as_float(wt_row["h1_max_lifetime"]))),
                    "h1_infinite_count_delta": format_float(relative_delta(as_float(row["h1_infinite_count"]), as_float(wt_row["h1_infinite_count"]))),
                    "h0_total_persistence_delta": format_float(relative_delta(as_float(row["h0_total_persistence"]), as_float(wt_row["h0_total_persistence"]))),
                    "h0_max_lifetime_delta": format_float(relative_delta(as_float(row["h0_max_lifetime"]), as_float(wt_row["h0_max_lifetime"]))),
                    "score_components": " | ".join(component_texts),
                }
            )

    run_specific_rows = list(score_rows)
    grouped_by_construct: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in run_specific_rows:
        grouped_by_construct[row["construct_id"]].append(row)

    for construct_id, rows in sorted(grouped_by_construct.items()):
        base = rows[0]
        mean_delta = statistics.fmean(as_float(row["ph_delta_vs_wt"]) for row in rows)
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
                "ph_delta_vs_wt": format_float(mean_delta),
                "ph_score_0_100": format_float(mean_score, 2),
                "h1_total_persistence_delta": format_float(statistics.fmean(as_float(row["h1_total_persistence_delta"]) for row in rows)),
                "h1_max_lifetime_delta": format_float(statistics.fmean(as_float(row["h1_max_lifetime_delta"]) for row in rows)),
                "h1_infinite_count_delta": format_float(statistics.fmean(as_float(row["h1_infinite_count_delta"]) for row in rows)),
                "h0_total_persistence_delta": format_float(statistics.fmean(as_float(row["h0_total_persistence_delta"]) for row in rows)),
                "h0_max_lifetime_delta": format_float(statistics.fmean(as_float(row["h0_max_lifetime_delta"]) for row in rows)),
                "score_components": " | ".join(f"{row['run_id']}:{row['ph_delta_vs_wt']}" for row in rows),
            }
        )
    return score_rows
