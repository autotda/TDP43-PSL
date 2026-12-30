from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Any

import petls
import numpy as np

from analysis import CONSTRUCTS, OUT, save_rows, summarize_eigenvalues
from native import build_simplex_tree
from robustness import (
    AMPLITUDE_SCALES, EPS, FILTRATION_SETTINGS, RUN_CONFIGS, SCORE_COMPONENTS,
    aggregate_construct_rows, as_float, compute_all_run_scores, format_float,
)


def build_scaled_restriction(amplitude_scale: float):
    def restriction(simplex: list[int], coface: list[int], sst: petls.sheaf_simplex_tree) -> float:
        if len(simplex) != 1 or len(coface) != 2:
            return 1.0
        vertex = simplex[0]
        edge = tuple(sorted(coface))
        node_data = sst.extra_data[(vertex,)]
        edge_data = sst.extra_data[edge]
        base_weight = as_float(edge_data["edge_weight"])
        additive_terms = [
            0.06 * abs(as_float(node_data["sheaf_charge"])),
            0.04 * abs(as_float(node_data["sheaf_hydropathy"])) / 4.5,
            0.08 * as_float(node_data["sheaf_rna_binding_prior"]),
            0.10 * as_float(node_data["sheaf_llps_prior"]),
            0.07 * as_float(node_data["sheaf_disorder_prior"]),
            0.05 * as_float(node_data["sheaf_ptm_prior"]),
            0.08 * as_float(node_data["sheaf_pathogenic_prior"]),
            0.12 * as_float(node_data["sheaf_mutation_prior"]),
            0.08 * as_float(node_data.get("coord_local_density")),
            0.06 * as_float(node_data.get("coord_burial_index")),
            0.05 * as_float(node_data.get("coord_ctd_neighbor_fraction")),
        ]
        if node_data["aa_is_aromatic"] == "1":
            additive_terms.append(0.03)
        if node_data["aa_is_positive"] == "1" or node_data["aa_is_negative"] == "1":
            additive_terms.append(0.02)
        amplitude = 1.0 + amplitude_scale * sum(additive_terms)
        return base_weight * amplitude

    return restriction


def assign_filtration(score: float, bins: tuple[tuple[float, float], ...]) -> str:
    for threshold, filtration in bins:
        if score >= threshold:
            return format_float(filtration, 2)
    return format_float(0.80, 2)


def mutate_edge_rows(edge_rows: list[dict[str, str]], bins: tuple[tuple[float, float], ...]) -> list[dict[str, str]]:
    mutated: list[dict[str, str]] = []
    for row in edge_rows:
        copied = dict(row)
        copied["filtration_value"] = assign_filtration(as_float(row["combined_edge_score"]), bins)
        mutated.append(copied)
    return mutated


def build_interval_rows_for_setting(
    *,
    setting_id: str,
    nodes: list[dict[str, str]],
    edges: list[dict[str, str]],
    amplitude_scale: float,
) -> list[dict[str, Any]]:
    node_rows = [row for row in nodes if row["construct_id"] in CONSTRUCTS]
    edge_rows = [row for row in edges if row["construct_id"] in CONSTRUCTS]
    interval_rows: list[dict[str, Any]] = []
    restriction = build_scaled_restriction(amplitude_scale)

    for run_config in RUN_CONFIGS:
        region_start = run_config["region_start"]
        region_end = run_config["region_end"]
        dims = run_config["dims"]
        run_scope = "full_length" if region_start is None else f"residues_{region_start}_{region_end}"

        for construct_id in CONSTRUCTS:
            construct_nodes = [row for row in node_rows if row["construct_id"] == construct_id]
            construct_edges = [row for row in edge_rows if row["construct_id"] == construct_id]
            simplex_tree, extra_data = build_simplex_tree(construct_nodes, construct_edges, region_start, region_end)
            sheaf_tree = petls.sheaf_simplex_tree(simplex_tree, extra_data, restriction)
            persistent_laplacian = petls.PersistentSheafLaplacian(sheaf_tree)
            filtrations = persistent_laplacian.get_all_filtrations()
            requests = persistent_laplacian.filtration_list_to_spectra_request(filtrations, dims)
            spectra = persistent_laplacian.spectra(request_list=requests)
            mutation_row = construct_nodes[0]
            for dim, filtration_a, filtration_b, eigenvalues in spectra:
                width = max(float(filtration_b) - float(filtration_a), 0.0)
                metrics = summarize_eigenvalues(eigenvalues)
                nonzero_eigenvalues = [float(value) for value in eigenvalues if float(value) > EPS]
                trace = sum(float(value) for value in eigenvalues)
                energy = sum(float(value) * float(value) for value in eigenvalues)
                mean_nonzero = statistics.fmean(nonzero_eigenvalues) if nonzero_eigenvalues else 0.0
                if len(nonzero_eigenvalues) <= 1:
                    entropy = 0.0
                else:
                    total = sum(nonzero_eigenvalues)
                    probabilities = [value / total for value in nonzero_eigenvalues if total > 0]
                    entropy = -sum(probability * math.log(probability) for probability in probabilities if probability > 0) / math.log(len(nonzero_eigenvalues))
                interval_rows.append(
                    {
                        "setting_id": setting_id,
                        "run_id": run_config["run_id"],
                        "run_scope": run_scope,
                        "construct_id": construct_id,
                        "variant_notation": mutation_row["variant_notation"],
                        "panel_role": mutation_row["panel_role"],
                        "region_start": region_start if region_start is not None else "",
                        "region_end": region_end if region_end is not None else "",
                        "node_count": simplex_tree.num_vertices(),
                        "edge_count": simplex_tree.num_simplices() - simplex_tree.num_vertices(),
                        "dim": dim,
                        "filtration_a": format_float(float(filtration_a), 2),
                        "filtration_b": format_float(float(filtration_b), 2),
                        "interval_width": format_float(width or .10, 2),
                        "is_zero_width_interval": "1" if width == 0 else "0",
                        "betti_estimate": metrics["betti_estimate"],
                        "min_nonzero": format_float(metrics["min_nonzero"]),
                        "max_eigenvalue": format_float(metrics["max_eigenvalue"]),
                        "spectral_trace": format_float(trace),
                        "spectral_energy": format_float(energy),
                        "mean_nonzero": format_float(mean_nonzero),
                        "spectral_entropy": format_float(entropy),
                    }
                )
    return interval_rows


def run_static_parameter_perturbations(
    nodes: list[dict[str, str]],
    edges: list[dict[str, str]],
    baseline_weights: dict[str, float],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    setting_rows: list[dict[str, Any]] = []
    rank1_frequency = defaultdict(int)
    parameter_scores: dict[str, dict[str, float]] = {}

    perturbations: list[tuple[str, str, float, tuple[tuple[float, float], ...]]] = [
        ("baseline", "baseline", AMPLITUDE_SCALES["baseline"], FILTRATION_SETTINGS["baseline"]),
        ("amplitude_low", "baseline", AMPLITUDE_SCALES["amplitude_low"], FILTRATION_SETTINGS["baseline"]),
        ("amplitude_high", "baseline", AMPLITUDE_SCALES["amplitude_high"], FILTRATION_SETTINGS["baseline"]),
        ("filtration_loose", "threshold_loose", AMPLITUDE_SCALES["baseline"], FILTRATION_SETTINGS["threshold_loose"]),
        ("filtration_tight", "threshold_tight", AMPLITUDE_SCALES["baseline"], FILTRATION_SETTINGS["threshold_tight"]),
    ]

    for setting_id, bin_label, amplitude_scale, bins in perturbations:
        mutated_edges = mutate_edge_rows(edges, bins)
        interval_rows = build_interval_rows_for_setting(
            setting_id=setting_id,
            nodes=nodes,
            edges=mutated_edges,
            amplitude_scale=amplitude_scale,
        )
        construct_rows = aggregate_construct_rows(interval_rows)
        _, all_rows = compute_all_run_scores(construct_rows, baseline_weights)
        parameter_scores[setting_id] = {row["construct_id"]: row["maturation_score_0_100"] for row in all_rows}
        top_row = min(all_rows, key=lambda item: item["rank"])
        rank1_frequency[top_row["construct_id"]] += 1
        runner_up_score = sorted(all_rows, key=lambda item: item["rank"])[1]["maturation_score_0_100"]
        for row in all_rows:
            setting_rows.append(
                {
                    "setting_id": setting_id,
                    "filtration_setting": bin_label,
                    "amplitude_scale": format_float(amplitude_scale, 2),
                    "construct_id": row["construct_id"],
                    "rank": row["rank"],
                    "score": format_float(row["maturation_score_0_100"], 4),
                    "delta": format_float(row["maturation_delta_vs_wt"], 6),
                    "runner_up_gap": format_float(row["maturation_score_0_100"] - runner_up_score, 4) if row["rank"] == 1 else "",
                }
            )

    summary = {
        "rank1_frequency": {construct_id: rank1_frequency[construct_id] / len(perturbations) for construct_id in CONSTRUCTS},
        "parameter_scores": parameter_scores,
    }
    return setting_rows, summary



def run(nodes, edges):
    rows, summary = run_static_parameter_perturbations(nodes, edges, dict(SCORE_COMPONENTS))
    save_rows(OUT / "parameter_perturbations.csv", rows)
    selected = [row for row in rows if row["construct_id"] == "M337V"]
    np.testing.assert_allclose([float(row["score"]) for row in selected],
                               [50.7269, 50.3883, 51.0674, 51.2673, 50.8857], atol=0.000051, rtol=0)
    return summary
