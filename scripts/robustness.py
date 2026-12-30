from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Any

import numpy as np

from analysis import (
    CONSTRUCTS, OUT, REFERENCE, calculate_scores, ranks_and_shares, read_rows,
    save_json, save_rows, strata_from_rows, summarize_eigenvalues,
)


RUN_CONFIGS = [
    {"run_id": "tdp43_petls_panel_full_dim0", "region_start": None, "region_end": None, "dims": [0]},
    {"run_id": "tdp43_petls_panel_ctd_dim01", "region_start": 267, "region_end": 414, "dims": [0, 1]},
]
SCORE_COMPONENTS = [
    ("d0_min_nonzero_weighted_mean", 0.35),
    ("d0_max_eigenvalue_weighted_mean", 0.25),
    ("d1_min_nonzero_weighted_mean", 0.20),
    ("d1_betti_estimate_weighted_mean", 0.20),
]
BASE_FILTRATION_BINS = (
    (0.90, 0.10),
    (0.80, 0.20),
    (0.70, 0.35),
    (0.60, 0.50),
    (0.50, 0.65),
)
FILTRATION_SETTINGS = {
    "baseline": BASE_FILTRATION_BINS,
    "threshold_loose": (
        (0.88, 0.10),
        (0.78, 0.20),
        (0.68, 0.35),
        (0.58, 0.50),
        (0.48, 0.65),
    ),
    "threshold_tight": (
        (0.92, 0.10),
        (0.82, 0.20),
        (0.72, 0.35),
        (0.62, 0.50),
        (0.52, 0.65),
    ),
}
AMPLITUDE_SCALES = {
    "baseline": 1.00,
    "amplitude_low": 0.75,
    "amplitude_high": 1.25,
}
BOOTSTRAP_REPS = 5000
RANDOM_WEIGHT_REPS = 5000
EPS = 1e-6


def as_float(value: str | float | int | None) -> float:
    if value in (None, ""):
        return 0.0
    return float(value)


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def format_float(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def format_weight_map(weights: dict[str, float]) -> str:
    return " | ".join(f"{column}:{weights[column]:.4f}" for column, _ in SCORE_COMPONENTS if column in weights)


def relative_delta(value: float, baseline: float) -> float:
    return (value - baseline) / max(abs(baseline), EPS)


def interval_unit_key(row: dict[str, str]) -> tuple[str, int, str, str]:
    return (row["run_id"], int(float(row["dim"])), row["filtration_a"], row["filtration_b"])


def aggregate_construct_rows(interval_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in interval_rows:
        grouped[(row["run_id"], row["construct_id"])].append(row)

    construct_rows: list[dict[str, Any]] = []
    for (run_id, construct_id), rows in sorted(grouped.items()):
        base = rows[0]
        output: dict[str, Any] = {
            "run_id": run_id,
            "run_scope": base["run_scope"],
            "construct_id": construct_id,
            "variant_notation": base["variant_notation"],
            "panel_role": base["panel_role"],
            "region_start": base["region_start"],
            "region_end": base["region_end"],
            "node_count": base["node_count"],
            "edge_count": base["edge_count"],
        }

        by_dim: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_dim[int(row["dim"])].append(row)

        for dim, dim_rows in sorted(by_dim.items()):
            dim_rows_sorted = sorted(dim_rows, key=lambda row: (as_float(row["filtration_a"]), as_float(row["filtration_b"])))
            weights = [as_float(row["interval_width"]) for row in dim_rows_sorted]
            weight_sum = sum(weights)
            output[f"d{dim}_interval_count"] = len(dim_rows_sorted)
            output[f"d{dim}_weight_sum"] = format_float(weight_sum, 2)
            output[f"d{dim}_filtration_path"] = "|".join(
                f"{row['filtration_a']}->{row['filtration_b']}" for row in dim_rows_sorted
            )

            for metric in ("betti_estimate", "min_nonzero", "max_eigenvalue"):
                values = [as_float(row[metric]) for row in dim_rows_sorted]
                weighted_mean = sum(value * weight for value, weight in zip(values, weights, strict=True)) / weight_sum if weight_sum else 0.0
                output[f"d{dim}_{metric}_weighted_mean"] = format_float(weighted_mean)
                output[f"d{dim}_{metric}_first"] = format_float(values[0])
                output[f"d{dim}_{metric}_last"] = format_float(values[-1])

        construct_rows.append(output)

    return construct_rows


def compute_component_deltas(row: dict[str, Any], wt_row: dict[str, Any]) -> dict[str, float]:
    deltas: dict[str, float] = {}
    for column, _ in SCORE_COMPONENTS:
        if column in row and column in wt_row and row[column] != "" and wt_row[column] != "":
            deltas[column] = relative_delta(as_float(row[column]), as_float(wt_row[column]))
    return deltas


def compute_all_run_scores(
    construct_rows: list[dict[str, Any]],
    weights: dict[str, float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows_by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in construct_rows:
        rows_by_run[row["run_id"]].append(row)

    run_rows: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    per_construct_raw: dict[str, list[float]] = defaultdict(list)

    for run_id, rows in sorted(rows_by_run.items()):
        wt_row = next(row for row in rows if row["construct_id"] == "WT")
        for row in sorted(rows, key=lambda item: item["construct_id"]):
            deltas = compute_component_deltas(row, wt_row)
            weight_sum = sum(weights[column] for column in weights if column in deltas)
            raw_score = sum(weights[column] * deltas[column] for column in weights if column in deltas) / weight_sum if weight_sum else 0.0
            score = clamp(50.0 + 25.0 * raw_score, 0.0, 100.0)
            run_rows.append(
                {
                    "run_id": run_id,
                    "construct_id": row["construct_id"],
                    "variant_notation": row["variant_notation"],
                    "panel_role": row["panel_role"],
                    "maturation_delta_vs_wt": raw_score,
                    "maturation_score_0_100": score,
                    **{f"delta::{column}": deltas.get(column, 0.0) for column, _ in SCORE_COMPONENTS},
                }
            )
            per_construct_raw[row["construct_id"]].append(raw_score)

    for construct_id in CONSTRUCTS:
        values = per_construct_raw[construct_id]
        mean_raw = statistics.fmean(values) if values else 0.0
        all_rows.append(
            {
                "construct_id": construct_id,
                "maturation_delta_vs_wt": mean_raw,
                "maturation_score_0_100": clamp(50.0 + 25.0 * mean_raw, 0.0, 100.0),
            }
        )

    ranked = sorted(all_rows, key=lambda item: (-item["maturation_score_0_100"], item["construct_id"]))
    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
    return run_rows, ranked


def score_lookup(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["construct_id"]: row for row in rows}


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def leave_one_interval_out(interval_rows: list[dict[str, Any]], weights: dict[str, float]) -> list[dict[str, Any]]:
    units = sorted({interval_unit_key(row) for row in interval_rows})
    output_rows: list[dict[str, Any]] = []
    for omitted_unit in units:
        retained_rows = [row for row in interval_rows if interval_unit_key(row) != omitted_unit]
        construct_rows = aggregate_construct_rows(retained_rows)
        _, all_rows = compute_all_run_scores(construct_rows, weights)
        for row in all_rows:
            output_rows.append(
                {
                    "omitted_run_id": omitted_unit[0],
                    "omitted_dim": omitted_unit[1],
                    "omitted_filtration_a": omitted_unit[2],
                    "omitted_filtration_b": omitted_unit[3],
                    "construct_id": row["construct_id"],
                    "rank": row["rank"],
                    "score": format_float(row["maturation_score_0_100"], 4),
                }
            )
    return output_rows


def leave_one_component_out(construct_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []
    for omitted_column, _ in SCORE_COMPONENTS:
        retained = {column: weight for column, weight in SCORE_COMPONENTS if column != omitted_column}
        weight_sum = sum(retained.values())
        normalized = {column: weight / weight_sum for column, weight in retained.items()}
        _, all_rows = compute_all_run_scores(construct_rows, normalized)
        for row in all_rows:
            output_rows.append(
                {
                    "omitted_component": omitted_column,
                    "construct_id": row["construct_id"],
                    "rank": row["rank"],
                    "score": format_float(row["maturation_score_0_100"], 4),
                    "weights": format_weight_map(normalized),
                }
            )
    return output_rows


def derive_pca_weights(construct_rows: list[dict[str, Any]]) -> tuple[dict[str, float], dict[str, Any]]:
    rows_by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in construct_rows:
        rows_by_run[row["run_id"]].append(row)

    mutant_vectors: list[list[float]] = []
    for run_id, rows in sorted(rows_by_run.items()):
        wt_row = next(row for row in rows if row["construct_id"] == "WT")
        for row in rows:
            if row["construct_id"] == "WT":
                continue
            deltas = compute_component_deltas(row, wt_row)
            mutant_vectors.append([deltas.get(column, 0.0) for column, _ in SCORE_COMPONENTS])

    matrix = np.asarray(mutant_vectors, dtype=float)
    column_means = matrix.mean(axis=0)
    column_stds = matrix.std(axis=0, ddof=0)
    column_stds = np.where(column_stds < EPS, 1.0, column_stds)
    standardized = (matrix - column_means) / column_stds
    covariance = np.cov(standardized, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    first_vector = eigenvectors[:, 0]
    if first_vector.sum() < 0:
        first_vector = -first_vector
    abs_loadings = np.abs(first_vector)
    weights = {column: float(abs_loadings[index] / abs_loadings.sum()) for index, (column, _) in enumerate(SCORE_COMPONENTS)}
    meta = {
        "explained_variance_ratio_pc1": float(eigenvalues[0] / max(eigenvalues.sum(), EPS)),
        "pc1_loadings": {column: float(first_vector[index]) for index, (column, _) in enumerate(SCORE_COMPONENTS)},
        "pc1_abs_weights": weights,
    }
    return weights, meta


def evaluate_weight_schemes(
    construct_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    seed: int = 20260324,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    scheme_rows: list[dict[str, Any]] = []
    random_rows: list[dict[str, Any]] = []
    scheme_weights: dict[str, dict[str, float]] = {
        "default_weighted": {column: weight for column, weight in SCORE_COMPONENTS},
        "equal_weighted": {column: 1.0 / len(SCORE_COMPONENTS) for column, _ in SCORE_COMPONENTS},
    }
    for column, _ in SCORE_COMPONENTS:
        scheme_weights[f"single::{column}"] = {column: 1.0}
    pca_weights, pca_meta = derive_pca_weights(construct_rows)
    scheme_weights["pca_weighted"] = pca_weights

    for scheme_id, weights in scheme_weights.items():
        _, all_rows = compute_all_run_scores(construct_rows, weights)
        for row in all_rows:
            scheme_rows.append(
                {
                    "scheme_id": scheme_id,
                    "construct_id": row["construct_id"],
                    "rank": row["rank"],
                    "score": format_float(row["maturation_score_0_100"], 4),
                    "delta": format_float(row["maturation_delta_vs_wt"], 6),
                    "weights": format_weight_map(weights),
                }
            )

    rank1_counts = defaultdict(int)
    pairwise_win_counts = defaultdict(int)
    baseline_map = score_lookup(baseline_rows)
    random_gap_values: list[float] = []
    for draw_id in range(RANDOM_WEIGHT_REPS):
        sampled = rng.dirichlet(np.ones(len(SCORE_COMPONENTS)))
        weights = {column: float(sampled[index]) for index, (column, _) in enumerate(SCORE_COMPONENTS)}
        _, all_rows = compute_all_run_scores(construct_rows, weights)
        score_map = score_lookup(all_rows)
        best = min(all_rows, key=lambda item: item["rank"])
        rank1_counts[best["construct_id"]] += 1
        random_gap_values.append(score_map["M337V"]["maturation_score_0_100"] - max(
            score_map["A315T"]["maturation_score_0_100"],
            score_map["Q331K"]["maturation_score_0_100"],
            score_map["Q343R"]["maturation_score_0_100"],
            score_map["WT"]["maturation_score_0_100"],
        ))
        for comparator in ("A315T", "Q331K", "Q343R", "WT"):
            if score_map["M337V"]["maturation_score_0_100"] > score_map[comparator]["maturation_score_0_100"]:
                pairwise_win_counts[f"M337V_vs_{comparator}"] += 1
        random_rows.append(
            {
                "draw_id": draw_id,
                "weights": format_weight_map(weights),
                "m337v_rank": score_map["M337V"]["rank"],
                "m337v_score": format_float(score_map["M337V"]["maturation_score_0_100"], 4),
                "runner_up_gap": format_float(random_gap_values[-1], 4),
            }
        )

    summary = {
        "baseline_scores": {construct_id: float(baseline_map[construct_id]["maturation_score_0_100"]) for construct_id in CONSTRUCTS},
        "rank1_frequency": {construct_id: rank1_counts[construct_id] / RANDOM_WEIGHT_REPS for construct_id in CONSTRUCTS},
        "pairwise_win_frequency": {
            comparison: pairwise_win_counts[comparison] / RANDOM_WEIGHT_REPS
            for comparison in sorted(pairwise_win_counts)
        },
        "runner_up_gap_ci": {
            "low": percentile(random_gap_values, 0.025),
            "median": percentile(random_gap_values, 0.50),
            "high": percentile(random_gap_values, 0.975),
        },
        "pca_meta": pca_meta,
    }
    return scheme_rows, random_rows, summary


FEATURE_COLUMNS = [
    "sheaf_charge",
    "sheaf_hydropathy",
    "sheaf_rna_binding_prior",
    "sheaf_disorder_prior",
    "sheaf_low_complexity_prior",
    "sheaf_llps_prior",
    "sheaf_ptm_prior",
    "sheaf_pathogenic_prior",
    "sheaf_mutation_prior",
    "sheaf_structure_confidence",
    "aa_is_aromatic",
    "aa_is_positive",
    "aa_is_negative",
]


def shuffle_node_features(
    nodes: list[dict[str, str]],
    rng: np.random.Generator,
) -> list[dict[str, str]]:
    shuffled = [dict(row) for row in nodes]
    row_indices_by_construct: dict[str, list[int]] = {}
    for index, row in enumerate(shuffled):
        row_indices_by_construct.setdefault(row["construct_id"], []).append(index)

    for construct_id, indices in row_indices_by_construct.items():
        for column in FEATURE_COLUMNS:
            values = [shuffled[index].get(column, "") for index in indices]
            permuted = rng.permutation(values)
            for index, value in zip(indices, permuted, strict=True):
                shuffled[index][column] = str(value)
    return shuffled



def sensitivity(records, nodes, edges):
    lookup = {row["construct_id"]: row for row in nodes}
    intervals = []
    for record in records:
        if record["model"] != "labeled_psl":
            continue
        full = record["scope"] == "full"
        construct = record["construct_id"]
        first, last = record["filtration_a"], record["filtration_b"]
        intervals.append(dict(record, run_id=RUN_CONFIGS[0 if full else 1]["run_id"], run_scope=record["scope"],
                              variant_notation=lookup[construct]["variant_notation"], panel_role=lookup[construct]["panel_role"],
                              region_start=1 if full else 267, region_end=414, node_count=414 if full else 148,
                              edge_count=sum(row["construct_id"] == construct and (full or int(row["source_residue_index"]) >= 267) for row in edges),
                              interval_width=f"{last-first if last>first else .10:.2f}",
                              **{field: format_float(record[field]) for field in ["min_nonzero", "max_eigenvalue"]}))
    weights = dict(SCORE_COMPONENTS)
    constructs = aggregate_construct_rows(intervals)
    _, primary = compute_all_run_scores(constructs, weights)
    omissions = leave_one_interval_out(intervals, weights)
    components = leave_one_component_out(constructs)
    schemes, draws, summary = evaluate_weight_schemes(constructs, primary)
    save_rows(OUT / "interval_omission.csv", omissions)
    save_rows(OUT / "component_omission.csv", components)
    save_rows(OUT / "weight_schemes.csv", schemes)
    save_rows(OUT / "dirichlet.csv", draws)
    save_json(OUT / "weight_summary.json", summary)
    counts = [sum(row["construct_id"] == "M337V" and row["rank"] == 1 for row in table)
              for table in (omissions, components)]
    if counts != [14, 4] or summary["rank1_frequency"]["M337V"] != 1:
        raise ValueError(f"Unexpected rank stability: {counts}")
    for scheme in ["equal_weighted", "pca_weighted"]:
        order = [row["construct_id"] for row in schemes if row["scheme_id"] == scheme]
        if order != [row["construct_id"] for row in primary]:
            raise ValueError(scheme)
    return {"rank1_omissions": counts, "random_weights": len(draws),
            "median_gap": summary["runner_up_gap_ci"]["median"]}


def feature_draw(index, nodes, edges):
    from native import panel
    group = shuffle_node_features(nodes, np.random.default_rng(20260507 + index))
    panel_rows = [{**row, **summarize_eigenvalues(row["eigenvalues"])}
                  for row in panel(group, edges, ["labeled_psl"])]
    values = calculate_scores(strata_from_rows(panel_rows), [.10] * 3)[0][0]
    gap = values[1] - values[[0, 2, 3, 4]].max()
    return dict(replicate_id=index, m337v_score=values[1], m337v_gap_vs_runner_up=gap)


def null_checks(records, nodes, edges, repetitions, workers=1):
    selected = [row for row in records if row["model"] == "labeled_psl"]
    strata = strata_from_rows(selected)
    weights = [.1] * 3
    primary = calculate_scores(strata, weights)[0][0]
    units = list(dict.fromkeys((row["scope"], row["dim"], row["filtration_a"], row["filtration_b"]) for row in selected))
    positions = {(item["name"], bounds): (index, slot) for index, item in enumerate(strata)
                 for slot, bounds in enumerate(item["units"])}
    generator = np.random.default_rng(20260507)
    permutations = np.array([[generator.permutation(4) + 1 for unit in units] for replicate in range(5000)])
    shuffled = [np.empty((len(permutations), *item["values"].shape)) for item in strata]
    for index, (scope, degree, start, end) in enumerate(units):
        group, slot = positions[(f"{scope}_d{degree}", (start, end))]
        values = strata[group]["values"][slot]
        shuffled[group][:, slot, 0] = values[0]
        for column in range(4):
            shuffled[group][np.arange(5000), slot, permutations[:, index, column]] = values[column + 1]
    flattened = [dict(item, values=block.reshape(-1, 5, 3)) for item, block in zip(strata, shuffled, strict=True)]
    draws = []
    for item, block in zip(flattened, shuffled, strict=True):
        item["widths"][-1] = .10
        item["widths"] = np.tile(item["widths"], len(permutations))
        draws.append(np.arange(len(item["values"])).reshape(len(permutations), -1))
    scores = calculate_scores(flattened, weights, draws)[0]
    gaps = scores[:, 1] - scores[:, [0, 2, 3, 4]].max(axis=1)
    observed_gap = primary[1] - primary[[0, 2, 3, 4]].max()
    saved = read_rows(REFERENCE / "construct_label_permutation_draws.csv")
    np.testing.assert_allclose(scores[:, 1], [float(row["m337v_score"]) for row in saved], atol=5.1e-7, rtol=0)
    np.testing.assert_allclose(gaps, [float(row["m337v_gap_vs_runner_up"]) for row in saved], atol=5.1e-7, rtol=0)
    feature = read_rows(REFERENCE / "feature_shuffle_null_draws.csv")
    if repetitions:
        if workers == 1:
            rebuilt = [feature_draw(index, nodes, edges) for index in range(repetitions)]
        else:
            from concurrent.futures import ProcessPoolExecutor
            from itertools import repeat
            with ProcessPoolExecutor(max_workers=workers) as pool:
                rebuilt = list(pool.map(feature_draw, range(repetitions), repeat(nodes), repeat(edges)))
        save_rows(OUT / "feature_shuffles.csv", rebuilt)
        for index, row in enumerate(rebuilt):
            for field in ("m337v_score", "m337v_gap_vs_runner_up"):
                np.testing.assert_allclose(row[field], float(feature[index][field]), rtol=0, atol=5.1e-7,
                                           err_msg=f"Feature shuffle {index}: {field}")
            feature[index] = row
    output = []
    for label, indices, margins in [
        ("interval", scores[:, 1], gaps),
        ("feature", [float(row["m337v_score"]) for row in feature], [float(row["m337v_gap_vs_runner_up"]) for row in feature])
    ]:
        for metric, observed, sample in [("index", primary[1], indices), ("gap", observed_gap, margins)]:
            exceed = np.count_nonzero(np.asarray(sample) >= observed - EPS)
            output.append(dict(null=label, metric=metric, mean=float(np.mean(sample)), sd=float(np.std(sample)),
                               p_one_sided=(exceed + 1) / (len(sample) + 1)))
    save_rows(OUT / "nulls.csv", output)
    np.testing.assert_allclose([row["p_one_sided"] for row in output], [12/5001, 31/5001, 4/51, 7/51], atol=1e-12)
    return {"interval_draws": len(scores), "feature_draws": len(feature), "feature_draws_recomputed": repetitions}
