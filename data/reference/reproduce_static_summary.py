from pathlib import Path
import csv
import itertools
import json

import numpy as np


DIRECTORY = Path(__file__).resolve().parent
CONSTRUCTS = ["WT", "M337V", "A315T", "Q331K", "Q343R"]
STRATA = ["full_d0", "ctd_d0", "ctd_d1"]
METRICS = ["min_nonzero", "max_eigenvalue", "betti_estimate"]


def read(name):
    with (DIRECTORY / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def rounded(values):
    return np.array([float(f"{value:.6f}") for value in values.flat]).reshape(values.shape)


def load():
    rows = read("static_spectral_records.csv")
    result = []
    for stratum in STRATA:
        records = [row for row in rows if row["stratum"] == stratum]
        intervals = sorted({(float(row["filtration_a"]), float(row["filtration_b"])) for row in records})
        values = np.zeros((len(intervals), len(CONSTRUCTS), len(METRICS)))
        for row in records:
            index = intervals.index((float(row["filtration_a"]), float(row["filtration_b"])))
            values[index, CONSTRUCTS.index(row["construct"])] = [float(row[metric]) for metric in METRICS]
        result.append((np.array([round(upper - lower, 8) for lower, upper in intervals]), values))
    return result


def score(strata, terminal_weights, draws=None):
    means = []
    for stratum_index, (widths, values) in enumerate(strata):
        weights = widths.copy()
        weights[-1] = terminal_weights[stratum_index]
        sampled = draws[stratum_index] if draws is not None else np.arange(len(weights) - int(weights[-1] == 0))[None, :]
        total = np.zeros((len(sampled), len(CONSTRUCTS), len(METRICS)))
        denominator = np.zeros(len(sampled))
        for position in range(sampled.shape[1]):
            selected = sampled[:, position]
            total += values[selected] * weights[selected, None, None]
            denominator += weights[selected]
        means.append(rounded(total / denominator[:, None, None]))
    deltas = [(mean - mean[:, :1]) / np.maximum(abs(mean[:, :1]), 1e-6) for mean in means]
    full = (.35 * deltas[0][:, :, 0] + .25 * deltas[0][:, :, 1]) / .60
    ctd = .35 * deltas[1][:, :, 0] + .25 * deltas[1][:, :, 1]
    ctd += .20 * deltas[2][:, :, 0]
    ctd += .20 * deltas[2][:, :, 2]
    return np.clip(50 + 25 * (full + ctd) / 2, 0, 100)


def ranks(values):
    alphabetical = np.array(sorted(range(len(CONSTRUCTS)), key=lambda index: CONSTRUCTS[index]))
    order = alphabetical[np.argsort(-values[:, alphabetical], axis=1, kind="stable")]
    result = np.empty_like(order)
    np.put_along_axis(result, order, np.arange(1, len(CONSTRUCTS) + 1)[None, :], axis=1)
    return result


def main():
    strata = load()
    generator = np.random.default_rng(20260324)
    draws = [np.empty((5000, len(widths)), dtype=int) for widths, _ in strata]
    for replicate in range(5000):
        for stratum_index, (widths, _) in enumerate(strata):
            draws[stratum_index][replicate] = np.sort(generator.integers(0, len(widths), size=len(widths)))
    baseline = score(strata, [.10] * 3)[0]
    bootstrap = score(strata, [.10] * 3, draws)
    frequencies = np.mean(ranks(bootstrap) == 1, axis=0)
    baseline_reference = {row["construct"]: row for row in read("static_baseline.csv")}
    for index, construct in enumerate(CONSTRUCTS):
        assert abs(baseline[index] - float(baseline_reference[construct]["score"])) < 1e-10
        assert frequencies[index] == float(baseline_reference[construct]["bootstrap_rank1_frequency"])
    assert frequencies[1] == .8884
    uniform = [row for row in read("terminal_weight_sensitivity.csv") if row["bootstrap_design"] == "retained_units" and row["setting_id"].startswith("uniform")]
    for row in uniform:
        observed = score(strata, [float(row["h_full_d0"])] * 3)[0]
        assert abs(observed[1] - float(row["M337V_score"])) < 1e-10
    grid_matches = 0
    for weights in itertools.product([0, .05, .10, .15, .20], repeat=3):
        grid_matches += int(np.array_equal(ranks(score(strata, weights))[0], ranks(baseline[None, :])[0]))
    assert grid_matches == 125
    result = dict(baseline=dict(zip(CONSTRUCTS, baseline.tolist())), rank1_frequencies=dict(zip(CONSTRUCTS, frequencies.tolist())),
                  matched_uniform_scores=len(uniform), matching_independent_grid_orders=grid_matches)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
