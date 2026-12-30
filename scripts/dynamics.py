from __future__ import annotations

import itertools
import math
import statistics
import struct
from collections import defaultdict
from typing import Any

import numpy as np
import yaml

from analysis import DATA, REFERENCE, OUT, read_rows, save_rows, verify_rows, summarize_eigenvalues
from projection import select_central_chain


EPS = TOL = 1e-6
BOOTSTRAP_REPS = 5000
BLOCK_SIZE = 10
LATE_WINDOW = 100
SCORE_COMPONENTS = [
    ("d0_min_nonzero_weighted_mean", 0.35),
    ("d0_max_eigenvalue_weighted_mean", 0.25),
    ("d1_min_nonzero_weighted_mean", 0.20),
    ("d1_betti_estimate_weighted_mean", 0.20),
]


def as_float(value: str | float | int | None) -> float:
    if value in (None, ""):
        return 0.0
    return float(value)


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def format_float(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def spectral_entropy(nonzero_eigenvalues: list[float]) -> float:
    if len(nonzero_eigenvalues) <= 1:
        return 0.0
    total = sum(nonzero_eigenvalues)
    if total <= 0:
        return 0.0
    probabilities = [value / total for value in nonzero_eigenvalues]
    return -sum(probability * math.log(probability) for probability in probabilities if probability > 0) / math.log(len(probabilities))


def relative_delta(value: float, baseline: float) -> float:
    return (value - baseline) / max(abs(baseline), 1e-6)


def score_from_components(row: dict[str, Any], baseline_row: dict[str, Any]) -> tuple[float, str]:
    weighted_sum = 0.0
    weight_total = 0.0
    parts: list[str] = []
    for column, weight in SCORE_COMPONENTS:
        if column not in row or column not in baseline_row:
            continue
        delta = relative_delta(as_float(row[column]), as_float(baseline_row[column]))
        weighted_sum += weight * delta
        weight_total += weight
        parts.append(f"{column}:{delta:.4f}")
    if weight_total == 0:
        return 0.0, ""
    return weighted_sum / weight_total, " | ".join(parts)


def aggregate_frame_rows(summary_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in summary_rows:
        grouped[(row["trajectory_id"], row["frame_id"])].append(row)

    frame_rows: list[dict[str, Any]] = []
    for (_, _), rows in sorted(grouped.items(), key=lambda item: (item[1][0]["trajectory_id"], as_float(item[1][0]["time_min"]))):
        base = rows[0]
        output: dict[str, Any] = {
            "trajectory_id": base["trajectory_id"],
            "frame_id": base["frame_id"],
            "frame_label": base.get("frame_label", base["frame_id"]),
            "construct_id": base["construct_id"],
            "condition_id": base["condition_id"],
            "condition_label": base.get("condition_label", base["condition_id"]),
            "time_min": base["time_min"],
            "phase_label": base.get("phase_label", ""),
            "wt_reference_trajectory_id": base.get("wt_reference_trajectory_id", base["trajectory_id"]),
            "expected_maturation_index": base.get("expected_maturation_index", base.get("expected_progress", "")),
            "expected_demixing_index": base.get("expected_demixing_index", ""),
            "expected_frap_mobile_fraction": base.get("expected_frap_mobile_fraction", ""),
            "expected_insolubility_index": base.get("expected_insolubility_index", ""),
            "node_count": base["node_count"],
            "edge_count": base["edge_count"],
        }

        by_dim: dict[int, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            by_dim[int(row["dim"])].append(row)

        for dim, dim_rows in sorted(by_dim.items()):
            dim_rows_sorted = sorted(dim_rows, key=lambda row: (as_float(row["filtration_a"]), as_float(row["filtration_b"])))
            weights = [as_float(row["interval_width"]) for row in dim_rows_sorted]
            weight_sum = sum(weights)
            output[f"d{dim}_interval_count"] = len(dim_rows_sorted)
            for metric in ("betti_estimate", "min_nonzero", "max_eigenvalue"):
                values = [as_float(row[metric]) for row in dim_rows_sorted]
                weighted_mean = sum(value * weight for value, weight in zip(values, weights, strict=True)) / weight_sum if weight_sum else 0.0
                output[f"d{dim}_{metric}_weighted_mean"] = format_float(weighted_mean)
                output[f"d{dim}_{metric}_first"] = format_float(values[0])
                output[f"d{dim}_{metric}_last"] = format_float(values[-1])

            synthetic_eigs = [as_float(row["min_nonzero"]) for row in dim_rows_sorted if as_float(row["min_nonzero"]) > TOL]
            output[f"d{dim}_spectral_entropy_proxy"] = format_float(spectral_entropy(synthetic_eigs))

        frame_rows.append(output)

    return frame_rows


def build_score_rows(frame_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_trajectory: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_reference: dict[tuple[str, str], dict[str, Any]] = {}
    for row in frame_rows:
        by_trajectory[row["trajectory_id"]].append(row)
        by_reference[(row["trajectory_id"], row["time_min"])] = row

    score_rows: list[dict[str, Any]] = []
    for trajectory_id, rows in sorted(by_trajectory.items()):
        rows_sorted = sorted(rows, key=lambda row: as_float(row["time_min"]))
        t0_row = rows_sorted[0]
        for row in rows_sorted:
            own_delta, own_parts = score_from_components(row, t0_row)
            matched_wt_row = by_reference[(row["wt_reference_trajectory_id"], row["time_min"])]
            matched_delta, matched_parts = score_from_components(row, matched_wt_row)
            score_rows.append(
                {
                    "trajectory_id": row["trajectory_id"],
                    "frame_id": row["frame_id"],
                    "frame_label": row["frame_label"],
                    "construct_id": row["construct_id"],
                    "condition_id": row["condition_id"],
                    "time_min": row["time_min"],
                    "phase_label": row["phase_label"],
                    "expected_maturation_index": row["expected_maturation_index"],
                    "expected_demixing_index": row["expected_demixing_index"],
                    "expected_frap_mobile_fraction": row["expected_frap_mobile_fraction"],
                    "expected_insolubility_index": row["expected_insolubility_index"],
                    "maturation_score_vs_t0": format_float(clamp(50.0 + 25.0 * own_delta, 0.0, 100.0), 2),
                    "maturation_delta_vs_t0": format_float(own_delta),
                    "maturation_score_vs_matched_wt": format_float(clamp(50.0 + 25.0 * matched_delta, 0.0, 100.0), 2),
                    "maturation_delta_vs_matched_wt": format_float(matched_delta),
                    "d0_min_nonzero_weighted_mean": row.get("d0_min_nonzero_weighted_mean", ""),
                    "d0_max_eigenvalue_weighted_mean": row.get("d0_max_eigenvalue_weighted_mean", ""),
                    "d1_min_nonzero_weighted_mean": row.get("d1_min_nonzero_weighted_mean", ""),
                    "d1_betti_estimate_weighted_mean": row.get("d1_betti_estimate_weighted_mean", ""),
                    "score_components_vs_t0": own_parts,
                    "score_components_vs_matched_wt": matched_parts,
                }
            )

    return score_rows


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    left = math.floor(position)
    right = math.ceil(position)
    if left == right:
        return ordered[left]
    weight = position - left
    return ordered[left] * (1.0 - weight) + ordered[right] * weight


def contiguous_block_means(values: list[float], block_size: int = BLOCK_SIZE) -> list[float]:
    if not values:
        return []
    blocks: list[float] = []
    for start in range(0, len(values), block_size):
        block = values[start : start + block_size]
        if block:
            blocks.append(statistics.fmean(block))
    return blocks


def bootstrap_diff_summary(left_blocks: list[float], right_blocks: list[float], *, seed: int) -> dict[str, float]:
    if not left_blocks or not right_blocks:
        return {"bootstrap_ci_low": 0.0, "bootstrap_ci_high": 0.0}
    rng = np.random.default_rng(seed)
    left = np.asarray(left_blocks, dtype=float)
    right = np.asarray(right_blocks, dtype=float)
    diffs = []
    for _ in range(BOOTSTRAP_REPS):
        draw_left = rng.choice(left, size=len(left), replace=True)
        draw_right = rng.choice(right, size=len(right), replace=True)
        diffs.append(float(draw_left.mean() - draw_right.mean()))
    return {
        "bootstrap_ci_low": percentile(diffs, 0.025),
        "bootstrap_ci_high": percentile(diffs, 0.975),
    }


def exact_permutation_pvalue(left_blocks: list[float], right_blocks: list[float], observed_diff: float) -> float:
    combined = list(left_blocks) + list(right_blocks)
    left_size = len(left_blocks)
    if left_size == 0 or len(combined) == left_size:
        return 1.0
    total = 0
    extreme = 0
    index_range = range(len(combined))
    for left_indices in itertools.combinations(index_range, left_size):
        mask = set(left_indices)
        left_mean = statistics.fmean(combined[index] for index in index_range if index in mask)
        right_mean = statistics.fmean(combined[index] for index in index_range if index not in mask)
        diff = left_mean - right_mean
        total += 1
        if diff >= observed_diff - EPS:
            extreme += 1
    return extreme / total if total else 1.0


def hedges_g(left_blocks: list[float], right_blocks: list[float]) -> float:
    if len(left_blocks) < 2 or len(right_blocks) < 2:
        return 0.0
    left_mean = statistics.fmean(left_blocks)
    right_mean = statistics.fmean(right_blocks)
    left_var = statistics.variance(left_blocks)
    right_var = statistics.variance(right_blocks)
    pooled_denom = ((len(left_blocks) - 1) * left_var + (len(right_blocks) - 1) * right_var) / (len(left_blocks) + len(right_blocks) - 2)
    if pooled_denom <= 0:
        return 0.0
    d = (left_mean - right_mean) / math.sqrt(pooled_denom)
    correction = 1.0 - (3.0 / (4.0 * (len(left_blocks) + len(right_blocks)) - 9.0))
    return d * correction



def condition_name(condition):
    return {"protein_only": "protein_only", "rna_rescue": "RNA_containing"}[condition]


def case_name(system):
    mode = system["analysis_set"].split("_", 1)[1]
    return system["case_id"].replace("rna_rescue", "RNA_containing") + "_cpu_" + mode


def configuration(name):
    path = REFERENCE / "simulation_parameters" / name / "config.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_frames(system):
    """Read the fixed-layout little-endian OpenMM DCDs in this dataset only."""
    name = case_name(system)
    path = DATA / "trajectories" / name / "trajectory.dcd"
    config = configuration(name)
    with path.open("rb") as stream:
        header = stream.read(276)
    marker, magic, count, first, stride = struct.unpack_from("<i4siii", header)
    atoms = struct.unpack_from("<i", header, 268)[0]
    expected = int(system["protein_chains"]) * 148 + int(system["rna_chains"]) * 24
    if (marker, magic, count, first, stride, atoms) != (84, b"CORD", int(system["projected_frames"]),
                                                     config["wfreq"], config["wfreq"], expected):
        raise ValueError(f"Unexpected trajectory format: {name}")
    if count * stride != config["steps"] or config["steps"] != int(system["production_steps"]):
        raise ValueError(f"Unexpected simulation length: {name}")
    axis = np.dtype([("start", "<i4"), ("values", "<f4", (atoms,)), ("end", "<i4")])
    periodic = struct.unpack_from("<i", header, 48)[0]
    cell = [("start", "<i4"), ("box", "<f8", (6,)), ("end", "<i4")] if periodic else []
    dtype = np.dtype([*cell, ("xyz", axis, (3,))])
    if path.stat().st_size != 276 + count * dtype.itemsize:
        raise ValueError(f"Truncated trajectory: {name}")
    records = np.fromfile(path, dtype=dtype, offset=276)
    for field in ("start", "end"):
        if (periodic and not (records[field] == 48).all()) or not (records["xyz"][field] == atoms * 4).all():
            raise ValueError(f"DCD marker mismatch: {name}")
    if periodic:
        np.testing.assert_allclose(records["box"][:, [0, 2, 5]], float(system["box_nm"]) * 10, atol=.001)
    coords = records["xyz"]["values"].transpose(0, 2, 1).copy()
    if not np.isfinite(coords).all():
        raise ValueError(name)
    return coords * np.float32(0.1) * np.float32(10.0)


def project(system, table, nodes, count):
    from projection import build_frame_nodes, build_frame_edges
    if count:
        from native import solve

    indices = list(range(267, 415))
    construct = system["construct_id"]
    base = {int(row["residue_index"]): row for row in nodes if row["construct_id"] == construct}
    candidates = [(index, np.arange(index * 148, (index + 1) * 148)) for index in range(24)]
    frames = load_frames(system)
    chains = np.concatenate((np.repeat(np.arange(24), 148), np.repeat(np.arange(24, 32), 24)))[:frames.shape[1]]
    selected = [row for row in table if row["construct_id"] == construct and row["condition_id"] == system["condition_id"]]
    lookup = {(int(row["time_min"]), int(row["dim"]), float(row["filtration_a"]), float(row["filtration_b"])): row for row in selected}
    if len(lookup) != len(selected) or len(selected) != 8 * len(frames):
        raise ValueError("Incomplete interval archive")
    rebuilt = []
    for index, frame in enumerate(frames):
        chosen, _, separation = select_central_chain(frame, candidates)
        first = lookup[index, 0, 0., 0.1]
        if chosen != int(first["selected_chain_index"]) or abs(float(first["selected_chain_distance_to_com"]) - separation) > .001:
            raise ValueError(f"Central-chain mismatch: {case_name(system)}, frame {index}")
        if index >= count:
            continue
        coords = frame[candidates[chosen][1]]
        frame_nodes = build_frame_nodes(first, base, coords, frame, chains, chosen, indices, 14.)
        frame_edges = build_frame_edges(first, base, coords, indices, 12.)
        if len(frame_edges) != int(first["edge_count"]):
            raise ValueError(f"Edge count mismatch: {case_name(system)}, frame {index}")
        for item in solve(frame_nodes, frame_edges, 267, 414, [0, 1]):
            start, end = item["filtration_a"], item["filtration_b"]
            key = (index, item["dim"], round(start, 2), round(end, 2))
            reference = lookup[key]
            metrics = summarize_eigenvalues(item["eigenvalues"])
            record = {**reference, **metrics, "interval_width": f"{end - start if end > start else .10:.2f}"}
            for field in ("min_nonzero", "max_eigenvalue"):
                record[field] = format(metrics[field], ".6f")
            for field in ("interval_width", "eigenvalue_count", "betti_estimate", "min_nonzero", "max_eigenvalue"):
                if float(record[field]) != float(reference[field]):
                    raise ValueError(f"{case_name(system)}, {key}, {field}: {record[field]} vs {reference[field]}")
            rebuilt.append(record)
    if len(rebuilt) != min(count, len(frames)) * 8:
        raise ValueError("Incomplete frame spectra")
    print(f"{case_name(system)}: {len(frames)} central chains, {len(rebuilt)//8} frames re-solved", flush=True)
    return rebuilt


def contrast(protein, rna, probe):
    block_size = 5 if probe else 10
    left = contiguous_block_means(protein[-100:], block_size)
    right = contiguous_block_means(rna[-100:], block_size)
    difference = statistics.fmean(left) - statistics.fmean(right)
    reported = round(statistics.fmean(protein), 3) - round(statistics.fmean(rna), 3) if probe else difference
    return {"protein_minus_rna_mean_gap" if probe else "late_mean_diff_protein_minus_rna": reported,
            **bootstrap_diff_summary(left, right, seed=2718 if probe else 1103),
            "block_effect_size_g": hedges_g(left, right),
            "permutation_pvalue_one_sided": exact_permutation_pvalue(left, right, difference)}


def run(nodes, count, workers=1):
    baseline = read_rows(DATA / "dynamic/baseline_c12_d14.csv")
    probe = read_rows(DATA / "dynamic/a315t.csv")
    systems = read_rows(REFERENCE / "simulation_systems.csv")
    jobs = [(system, probe if system["analysis_set"].startswith("A315T") else baseline, nodes, count)
            for system in systems]
    if workers > 1 and count:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(project, *job) for job in jobs]
            recomputed = [row for task in tasks for row in task.result()]
    else:
        recomputed = [row for job in jobs for row in project(*job)]
    if recomputed:
        save_rows(OUT / "dcd_recomputed.csv", recomputed)
    summaries, cutoffs = [], []
    for setting in [*read_rows(REFERENCE / "dynamic_cutoff_sensitivity.csv"), {"setting_id": "a315t"}]:
        name = setting["setting_id"]
        short = name == "a315t"
        variant = "A315T" if short else "M337V"
        primary = short or name.startswith("baseline")
        table = (probe if short else baseline) if primary else read_rows(DATA / "dynamic" / (name + ".csv"))
        if primary and count:
            selected = [row for row in recomputed if ("a315t" in row["trajectory_id"]) == short]
            table = selected + [row for row in table if int(row["time_min"]) >= count]
        scores = build_score_rows(aggregate_frame_rows(table))
        save_rows(OUT / f"{name}_scores.csv", scores)
        values = []
        for condition in ("protein_only", "rna_rescue"):
            selected = [row for row in scores if row["construct_id"] == variant and row["condition_id"] == condition]
            series = [float(row["maturation_score_vs_matched_wt"]) for row in selected]
            values.append(series)
            if primary:
                label = condition_name(condition)
                frames = [dict(frame_id=row["frame_id"], saved_frame_index=row["time_min"],
                               matched_WT_score=row["maturation_score_vs_matched_wt"],
                               self_reference_score=row["maturation_score_vs_t0"]) for row in selected]
                verify_rows(frames, f"{variant}_{label}_frame_scores.csv", ["frame_id"])
                tail = 10 if short else 100
                summaries.append(dict(variant=variant, condition=label.replace("_", " "), frames=len(series),
                                      mean=statistics.fmean(series), median=statistics.median(series), final=series[-1],
                                      tail_frames=tail, tail_mean=statistics.fmean(series[-tail:]),
                                      frames_at_ceiling=series.count(100.), frames_gt70=sum(value > 70 for value in series),
                                      frames_lt50=sum(value < 50 for value in series)))
        result = contrast(*values, short)
        if short:
            save_rows(OUT / "A315T_condition_statistics.csv", [result])
            verify_rows([result], "A315T_condition_statistics.csv", [], .00000051)
        else:
            cutoffs.append(dict(setting_id=name, contact_cutoff=setting["contact_cutoff"], density_cutoff=setting["density_cutoff"],
                                protein_last100_mean_score_vs_matched_wt=round(statistics.fmean(values[0][-100:]), 3),
                                rna_last100_mean_score_vs_matched_wt=round(statistics.fmean(values[1][-100:]), 3), **result))
    save_rows(OUT / "dynamic_summary.csv", summaries)
    save_rows(OUT / "cutoffs.csv", cutoffs)
    verify_rows(summaries, "dynamic_summary.csv", ["variant", "condition"])
    verify_rows(cutoffs, "dynamic_cutoff_sensitivity.csv", ["setting_id"], .00000051)
    return {"trajectories": len(systems), "central_chains_checked": sum(int(row["projected_frames"]) for row in systems),
            "frames_recomputed_from_coordinates": len(recomputed) // 8, "cutoff_settings": len(cutoffs),
            "matched_frames": sum(row["frames"] for row in summaries), "summaries": summaries}
