from __future__ import annotations

from typing import Any

import gudhi
import numpy as np
import petls

from analysis import (
    CONSTRUCTS, MODELS, OUT, REFERENCE, SCOPES, calculate_scores, ranks_and_shares,
    read_rows, save_rows, strata_from_rows, summarize_eigenvalues, verify_rows,
)


def as_float(value: str) -> float:
    return float(value) if value else 0.0


def make_restriction():
    def restriction(simplex: list[int], coface: list[int], sst: petls.sheaf_simplex_tree) -> float:
        if len(simplex) != 1 or len(coface) != 2:
            return 1.0
        vertex = simplex[0]
        edge = tuple(sorted(coface))
        node_data = sst.extra_data[(vertex,)]
        edge_data = sst.extra_data[edge]
        base_weight = as_float(edge_data["edge_weight"])
        amplitude = 1.0
        amplitude += 0.06 * abs(as_float(node_data["sheaf_charge"]))
        amplitude += 0.04 * abs(as_float(node_data["sheaf_hydropathy"])) / 4.5
        amplitude += 0.08 * as_float(node_data["sheaf_rna_binding_prior"])
        amplitude += 0.10 * as_float(node_data["sheaf_llps_prior"])
        amplitude += 0.07 * as_float(node_data["sheaf_disorder_prior"])
        amplitude += 0.05 * as_float(node_data["sheaf_ptm_prior"])
        amplitude += 0.08 * as_float(node_data["sheaf_pathogenic_prior"])
        amplitude += 0.12 * as_float(node_data["sheaf_mutation_prior"])
        amplitude += 0.08 * as_float(node_data.get("coord_local_density"))
        amplitude += 0.06 * as_float(node_data.get("coord_burial_index"))
        amplitude += 0.05 * as_float(node_data.get("coord_ctd_neighbor_fraction"))
        if node_data["aa_is_aromatic"] == "1":
            amplitude += 0.03
        if node_data["aa_is_positive"] == "1" or node_data["aa_is_negative"] == "1":
            amplitude += 0.02
        return base_weight * amplitude

    return restriction


def build_simplex_tree(
    node_rows: list[dict[str, str]],
    edge_rows: list[dict[str, str]],
    region_start: int | None,
    region_end: int | None,
) -> tuple[gudhi.SimplexTree, dict[tuple[int, ...], dict[str, str]]]:
    simplex_tree = gudhi.SimplexTree()
    extra_data: dict[tuple[int, ...], dict[str, str]] = {}

    for node in node_rows:
        position = int(node["residue_index"])
        if region_start is not None and position < region_start:
            continue
        if region_end is not None and position > region_end:
            continue
        simplex_tree.insert([position], filtration=0.0)
        extra_data[(position,)] = node

    for edge in edge_rows:
        start = int(edge["source_residue_index"])
        end = int(edge["target_residue_index"])
        if region_start is not None and (start < region_start or end < region_start):
            continue
        if region_end is not None and (start > region_end or end > region_end):
            continue
        if (start,) not in extra_data or (end,) not in extra_data:
            continue
        filtration = as_float(edge["filtration_value"])
        simplex_tree.insert([start, end], filtration=filtration)
        extra_data[(start, end)] = edge

    return simplex_tree, extra_data


def unit_restriction(simplex, coface, sheaf_tree):
    return 1.0


def edge_restriction(simplex, coface, sheaf_tree):
    if len(simplex) == 1 and len(coface) == 2:
        return float(sheaf_tree.extra_data[tuple(sorted(coface))]["edge_weight"])
    return 1.0



def solve(nodes, edges, lower, upper, degrees, model="labeled_psl"):
    tree, extra = build_simplex_tree(nodes, edges, lower, upper)
    if model == "standard_pl":
        operator = petls.Complex(simplex_tree=tree, eigs_Algorithm="selfadjoint", up_Algorithm="schur")
    else:
        restriction = {"labeled_psl": make_restriction(), "edge_weighted_pl": edge_restriction,
                       "identity_sheaf_check": unit_restriction}[model]
        operator = petls.PersistentSheafLaplacian(petls.sheaf_simplex_tree(tree, extra, restriction))
    if operator.flipped:
        raise ValueError("Unexpected PETLS orientation")
    requests = operator.filtration_list_to_spectra_request(operator.get_all_filtrations(), degrees)
    for degree, start, end, values in operator.spectra(request_list=requests):
        yield dict(dim=degree, filtration_a=start, filtration_b=end, eigenvalues=list(values))


def panel(nodes, edges, models=MODELS):
    rows = []
    for model in models:
        for scope, _, lower, upper, degrees in SCOPES:
            for construct in CONSTRUCTS:
                selected_nodes = [row for row in nodes if row["construct_id"] == construct]
                selected_edges = [row for row in edges if row["construct_id"] == construct]
                for record in solve(selected_nodes, selected_edges, lower, upper, degrees, model):
                    rows.append(dict(model=model, scope=scope, construct_id=construct, **record))
        print(f"Computed {model}: {len(rows)} spectra so far", flush=True)
    return rows


def compare(observed, archived):
    def index(records):
        return {(row["model"], row["scope"], row["construct_id"], row["dim"],
                 row["filtration_a"], row["filtration_b"]): row["eigenvalues"] for row in records}
    actual, original = index(observed), index(archived)
    if actual.keys() != original.keys() or len(actual) != 280:
        raise ValueError("PETLS interval or construct mismatch")
    maximum = 0.0
    for key, values in actual.items():
        maximum = max(maximum, float(np.max(np.abs(np.subtract(values, original[key])), initial=0)))
        if key[0] == "standard_pl":
            np.testing.assert_array_equal(values, actual[("identity_sheaf_check", *key[1:])])
    return maximum


def ablations(nodes, edges):
    from scipy.stats import spearmanr
    interventions = read_rows(REFERENCE / "archived_driver_controls.csv")
    channels = ["backbone", "local_skip", "region_window", "panel_context", "ctd_affinity"]
    features = [["sheaf_" + name + "_prior"] for name in ["pathogenic", "llps", "disorder", "rna_binding"]]
    features += [["sheaf_charge", "sheaf_hydropathy", "aa_is_aromatic", "aa_is_positive", "aa_is_negative"], ["sheaf_mutation_prior"]]

    def score(group, links):
        spectra = panel(group, links, ["labeled_psl"])
        rows = [{**item, **summarize_eigenvalues(item["eigenvalues"])} for item in spectra]
        return calculate_scores(strata_from_rows(rows), [.1] * 3)[0][0]

    baseline = score(nodes, edges)
    observed = []
    for index, entry in enumerate(interventions):
        if index < len(channels):
            links = [row for row in edges if channels[index] not in row["edge_types"].split("|")]
            points = score(nodes, links)
        else:
            change = dict.fromkeys(features[index - len(channels)], "0")
            points = score([{**node, **change} for node in nodes], edges)
        observed.append(dict(intervention=entry["intervention"], M337V_score=points[1],
                             M337V_rank=ranks_and_shares(points[None, :])[0][0, 1],
                             spearman=spearmanr(points, baseline).statistic,
                             score_correlation=np.corrcoef(points, baseline)[0, 1]))
    save_rows(OUT / "ablations.csv", observed)
    verify_rows(observed, "archived_driver_controls.csv", ["intervention"], 0.000051)
    attenuation = []
    for factor in (1., .75, .50, .25, 0.):
        scaled = [dict(node, sheaf_mutation_prior=str(float(node["sheaf_mutation_prior"]) * factor)) for node in nodes]
        points = score(scaled, edges) if factor != 1. else baseline
        attenuation.append(dict(factor=f"{factor:.2f}", M337V_score=points[1],
                                rank=ranks_and_shares(points[None, :])[0][0, 1],
                                gap_other_mutant=points[1] - points[2:].max(), gap_WT=points[1] - points[0]))
    save_rows(OUT / "attenuation.csv", attenuation)
    verify_rows(attenuation, "mutation_term_attenuation.csv", ["factor"], .000051)
    return {"ablations": len(observed), "attenuation": len(attenuation)}
