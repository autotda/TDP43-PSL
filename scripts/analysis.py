from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REFERENCE = DATA / "reference"
OUT = ROOT / "results"
CONSTRUCTS = ["WT", "M337V", "A315T", "Q331K", "Q343R"]
METRICS = ["min_nonzero", "max_eigenvalue", "betti_estimate"]


MODELS = ["labeled_psl", "standard_pl", "edge_weighted_pl", "identity_sheaf_check"]
PRIMARY_MODELS = MODELS[:3]
SCOPES = [("full", "full_dim0", None, None, [0]), ("ctd", "ctd_dim01", 267, 414, [0, 1])]


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def save_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_eigenvalues(eigenvalues: list[float], tol: float = 1e-6) -> dict[str, Any]:
    nonzero = [value for value in eigenvalues if value > tol]
    return {
        "eigenvalue_count": len(eigenvalues),
        "betti_estimate": sum(1 for value in eigenvalues if value <= tol),
        "min_nonzero": min(nonzero) if nonzero else 0.0,
        "max_eigenvalue": max(eigenvalues) if eigenvalues else 0.0,
    }


def decimal_round(values, digits=6):
    flat = np.fromiter((float(f"{value:.{digits}f}") for value in np.asarray(values).flat), dtype=float)
    return flat.reshape(np.asarray(values).shape)


def make_draws(strata, terminal_weights, replicates, seed, mode):
    generator = np.random.default_rng(seed)
    counts = []
    for stratum, terminal_weight in zip(strata, terminal_weights):
        count = len(stratum["units"]) - 1
        counts.append(count + int(mode == "retained_units" and terminal_weight > 0))
    draws = [np.empty((replicates, count), dtype=int) for count in counts]
    for replicate in range(replicates):
        for stratum_index, count in enumerate(counts):
            draws[stratum_index][replicate] = generator.integers(0, count, size=count)
    for stratum_index, stratum in enumerate(strata):
        if mode == "terminal_fixed" and terminal_weights[stratum_index] > 0:
            terminal = np.full((replicates, 1), len(stratum["units"]) - 1, dtype=int)
            draws[stratum_index] = np.concatenate((draws[stratum_index], terminal), axis=1)
        draws[stratum_index].sort(axis=1)
    return draws


def calculate_scores(strata, terminal_weights, draws=None):
    if draws is None:
        draws = [np.arange(len(stratum["units"]) - int(weight == 0))[None, :]
                 for stratum, weight in zip(strata, terminal_weights)]
    means = []
    for stratum, terminal_weight, sampled in zip(strata, terminal_weights, draws):
        weights = stratum["widths"].copy()
        weights[-1] = terminal_weight
        total = np.zeros((len(sampled), len(CONSTRUCTS), len(METRICS)))
        denominator = np.zeros(len(sampled))
        for position in range(sampled.shape[1]):
            indices = sampled[:, position]
            current_weights = weights[indices]
            total += stratum["values"][indices] * current_weights[:, None, None]
            denominator += current_weights
        assert np.all(denominator > 0)
        means.append(decimal_round(total / denominator[:, None, None]))
    deltas = [(values - values[:, :1, :]) / np.maximum(np.abs(values[:, :1, :]), 1e-6) for values in means]
    full_raw = (0.35 * deltas[0][:, :, 0] + 0.25 * deltas[0][:, :, 1]) / (0.35 + 0.25)
    ctd_raw = 0.35 * deltas[1][:, :, 0] + 0.25 * deltas[1][:, :, 1]
    ctd_raw += 0.20 * deltas[2][:, :, 0]
    ctd_raw += 0.20 * deltas[2][:, :, 2]
    panel_raw = (ctd_raw + full_raw) / 2
    scores = np.clip(50 + 25 * panel_raw, 0, 100)
    return scores, np.stack((full_raw, ctd_raw), axis=1), means


def strata_from_rows(rows):
    strata = []
    for scope, degree in [("full", 0), ("ctd", 0), ("ctd", 1)]:
        selected = [row for row in rows if row["scope"] == scope and int(row["dim"]) == degree]
        units = sorted({(float(row["filtration_a"]), float(row["filtration_b"])) for row in selected})
        values = np.zeros((len(units), len(CONSTRUCTS), len(METRICS)))
        seen = set()
        for row in selected:
            bounds = (float(row["filtration_a"]), float(row["filtration_b"]))
            position = (units.index(bounds), CONSTRUCTS.index(row["construct_id"]))
            assert position not in seen
            seen.add(position)
            values[position] = [float(f"{float(row[metric]):.6f}") for metric in METRICS]
        assert len(seen) == len(units) * len(CONSTRUCTS)
        strata.append({"name": f"{scope}_d{degree}", "units": units,
                       "widths": np.array([round(upper - lower, 8) for lower, upper in units]), "values": values})
    return strata


def ranks_and_shares(scores):
    differences = scores[:, :, None] - scores[:, None, :]
    ties = np.abs(differences) <= 1e-9
    ranks = 1 + np.sum(differences < -1e-9, axis=2) + (np.sum(ties, axis=2) - 1) / 2
    tops = np.abs(scores - scores.max(axis=1, keepdims=True)) <= 1e-9
    shares = tops / tops.sum(axis=1, keepdims=True)
    return ranks, shares


def summarize(rows):
    strata = {model: strata_from_rows([row for row in rows if row["model"] == model]) for model in MODELS}
    draw_indices = make_draws(strata["labeled_psl"], [.1] * 3, 5000, 20260324, "retained_units")
    previous_draws = json.loads((REFERENCE / "direct_pl_bootstrap_draws.json").read_text())
    assert all(draw.tolist() == previous_draws[stratum["name"]] for stratum, draw in zip(strata["labeled_psl"], draw_indices, strict=True))
    points, samples, score_rows, component_rows, bootstrap_rows = {}, {}, [], [], []
    for model in MODELS:
        point, raw, means = calculate_scores(strata[model], [.1] * 3)
        sampled, _, _ = calculate_scores(strata[model], [.1] * 3, draw_indices)
        points[model], samples[model] = point[0], sampled
        ranks, _ = ranks_and_shares(point)
        _, shares = ranks_and_shares(sampled)
        for index, construct in enumerate(CONSTRUCTS):
            low, high = np.quantile(sampled[:, index], [.025, .975])
            score_rows.append({"model": model, "construct": construct, "score": float(point[0, index]),
                               "rank": float(ranks[0, index]), "bootstrap_low": float(low), "bootstrap_high": float(high),
                               "top_rank_share": float(shares[:, index].mean()),
                               "full_score": float(50 + 25 * raw[0, 0, index]), "ctd_score": float(50 + 25 * raw[0, 1, index])})
        for stratum, mean in zip(strata[model], means, strict=True):
            for index, construct in enumerate(CONSTRUCTS):
                for metric_index, metric in enumerate(["min_nonzero", "max_eigenvalue", "betti_estimate"]):
                    value, reference = float(mean[0, index, metric_index]), float(mean[0, 0, metric_index])
                    component_rows.append({"model": model, "stratum": stratum["name"], "construct": construct,
                                           "metric": metric, "weighted_mean": value, "wt_mean": reference,
                                           "relative_delta": (value - reference) / max(abs(reference), 1e-6)})
        for replicate in range(5000):
            bootstrap_rows.append({"model": model, "replicate": replicate + 1,
                                   **{construct: float(sampled[replicate, index]) for index, construct in enumerate(CONSTRUCTS)}})
    paired_rows = []
    for control in ["standard_pl", "edge_weighted_pl"]:
        for rival in ["WT", "A315T", "Q331K", "Q343R", "strongest_other_mutant"]:
            if rival == "strongest_other_mutant":
                psl_rival, control_rival = samples["labeled_psl"][:, 2:].max(axis=1), samples[control][:, 2:].max(axis=1)
                psl_point_rival, control_point_rival = points["labeled_psl"][2:].max(), points[control][2:].max()
            else:
                index = CONSTRUCTS.index(rival)
                psl_rival, control_rival = samples["labeled_psl"][:, index], samples[control][:, index]
                psl_point_rival, control_point_rival = points["labeled_psl"][index], points[control][index]
            psl_gap = samples["labeled_psl"][:, 1] - psl_rival
            control_gap = samples[control][:, 1] - control_rival
            delta = psl_gap - control_gap
            low, high = np.quantile(delta, [.025, .975])
            paired_rows.append({"control": control, "contrast": "M337V_minus_" + rival,
                                "psl_gap": float(points["labeled_psl"][1] - psl_point_rival),
                                "control_gap": float(points[control][1] - control_point_rival),
                                "gap_improvement": float(points["labeled_psl"][1] - psl_point_rival - points[control][1] + control_point_rival),
                                "paired_low": float(low), "paired_high": float(high),
                                "psl_gap_low": float(np.quantile(psl_gap, .025)), "psl_gap_high": float(np.quantile(psl_gap, .975)),
                                "control_gap_low": float(np.quantile(control_gap, .025)), "control_gap_high": float(np.quantile(control_gap, .975))})
    save_rows(OUT / "scores_and_ranks.csv", score_rows)
    save_rows(OUT / "component_deltas.csv", component_rows)
    save_rows(OUT / "paired_gap_comparisons.csv", paired_rows)
    save_rows(OUT / "paired_bootstrap_scores.csv", bootstrap_rows)
    save_json(OUT / "bootstrap_draws.json", previous_draws)
    return [row for row in score_rows if row["model"] in PRIMARY_MODELS], paired_rows



def verify_rows(actual, reference, fields, tolerance=1e-10):
    expected = read_rows(REFERENCE / reference)
    def key(row):
        return tuple(str(row[field]) for field in fields)
    indexed = {key(row): row for row in actual}
    if len(indexed) != len(actual) or len(actual) != len(expected):
        raise ValueError(f"Wrong row count or duplicate keys: {reference}")
    for field in expected[0]:
        if field not in fields:
            observed = [float(indexed[key(row)][field]) for row in expected]
            np.testing.assert_allclose(observed, [float(row[field]) for row in expected], atol=tolerance, rtol=0,
                                       err_msg=f"{reference}, {field}")


def from_spectra(spectra):
    records = []
    for item in spectra:
        values = item["eigenvalues"]
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite eigenvalue")
        record = {field: item[field] for field in ("model", "scope", "construct_id", "dim", "filtration_a", "filtration_b")}
        records.append({**record, **summarize_eigenvalues(values)})
    save_rows(OUT / "interval_metrics.csv", records)
    scores, contrasts = summarize(records)
    verify_rows(scores, "direct_pl_scores.csv", ["model", "construct"])
    verify_rows(contrasts, "direct_pl_paired_comparisons.csv", ["control", "contrast"])
    verify_rows(read_rows(OUT / "paired_bootstrap_scores.csv"), "direct_pl_paired_bootstrap_scores.csv", ["model", "replicate"])
    strata = strata_from_rows([row for row in records if row["model"] == "labeled_psl"])
    settings = read_rows(REFERENCE / "terminal_weight_sensitivity.csv")
    cache = {}
    sensitivity = []
    for row in settings:
        weights = [float(row["h_" + item["name"]]) for item in strata]
        mode = row["bootstrap_design"]
        cache_key = (mode, tuple(weight > 0 for weight in weights))
        if cache_key not in cache:
            cache[cache_key] = make_draws(strata, weights, 5000, 20260324, mode)
        point = calculate_scores(strata, weights)[0][0]
        samples = calculate_scores(strata, weights, cache[cache_key])[0]
        frequency = ranks_and_shares(samples)[1][:, 1].mean()
        np.testing.assert_allclose([point[1], frequency], [float(row["M337V_score"]), float(row["M337V_bootstrap_rank1_frequency"])],
                                   atol=1e-10, rtol=0, err_msg=str(cache_key) + row["setting_id"])
        sensitivity.append(dict(setting=row["setting_id"], mode=mode, score=point[1], first=frequency))
    save_rows(OUT / "weight_sensitivity.csv", sensitivity)
    grid = []
    for weights in itertools.product([0, .05, .10, .15, .20], repeat=3):
        values = calculate_scores(strata, weights)[0][0]
        grid.append({**{"h_" + item["name"]: weight for item, weight in zip(strata, weights, strict=True)},
                     **dict(zip(CONSTRUCTS, values, strict=True))})
    saved_grid = read_rows(REFERENCE / "terminal_weight_independent_grid.csv")
    for computed, expected in zip(grid, saved_grid, strict=True):
        np.testing.assert_allclose(list(computed.values()), [float(expected[key if key.startswith("h_") else "score_" + key]) for key in computed], rtol=0, atol=1e-10)
    save_rows(OUT / "terminal_grid.csv", grid)
    mutants = calculate_scores(strata, [.10] * 3)[0][0, 1:]
    permutations = list(itertools.permutations(mutants))
    extreme = int(sum(assignment[0] >= mutants[0] for assignment in permutations))
    return records, {"spectra": len(spectra), "bootstrap_draws": 5000, "terminal_settings": len(settings), "grid": len(grid),
            "label_permutation": {"extreme": extreme, "total": len(permutations), "p": extreme / len(permutations)},
            "M337V": {row["model"]: [row["score"], row["top_rank_share"]] for row in scores if row["construct"] == "M337V"},
            "paired": [row for row in contrasts if row["contrast"].endswith("strongest_other_mutant")]}
