from __future__ import annotations

from typing import Any

import numpy as np


PANEL_POSITIONS = {315, 331, 337, 343}


def parse_float(value: str | float | int | None) -> float:
    if value in (None, ""):
        return 0.0
    return float(value)


def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, value))


def format_float(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def distance(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.linalg.norm(left - right))


def edge_span_class(sequence_separation: int) -> str:
    if sequence_separation == 1:
        return "backbone"
    if sequence_separation <= 2:
        return "local_skip"
    if sequence_separation <= 8:
        return "local_patch"
    if sequence_separation <= 24:
        return "mesoscale"
    return "long_range"


def primary_region(node: dict[str, str]) -> str:
    domains = node["uniprot_domains"]
    motifs = node["uniprot_motifs"]
    if "RRM 1" in domains:
        return "RRM1"
    if "RRM 2" in domains:
        return "RRM2"
    if "Nuclear localization signal" in motifs:
        return "NLS"
    if "Nuclear export signal" in motifs:
        return "NES"
    if node["is_ctd_lcd"] == "1":
        return "CTD_LCD"
    if node["is_disordered"] == "1":
        return "IDR"
    return "other"


def pair_region_context(left: dict[str, str], right: dict[str, str]) -> str:
    left_region = primary_region(left)
    right_region = primary_region(right)
    if left_region == right_region:
        return left_region
    return "|".join(sorted({left_region, right_region}))


def charge_pattern(left: dict[str, str], right: dict[str, str]) -> str:
    left_charge = int(float(left["aa_charge_sign"]))
    right_charge = int(float(right["aa_charge_sign"]))
    if left_charge == 0 and right_charge == 0:
        return "neutral_neutral"
    if left_charge == 0 or right_charge == 0:
        return "mixed_neutral"
    if left_charge * right_charge < 0:
        return "opposite_charges"
    return "same_charge"


def contact_strength(distance_value: float, cutoff: float) -> float:
    return clamp(1.0 - (distance_value / cutoff))


def filtration_from_score(score: float) -> float:
    if score >= 0.90:
        return 0.10
    if score >= 0.80:
        return 0.20
    if score >= 0.70:
        return 0.35
    if score >= 0.60:
        return 0.50
    if score >= 0.50:
        return 0.65
    return 0.80


def base_feature_bundle(left: dict[str, str], right: dict[str, str]) -> dict[str, float]:
    return {
        "llps_mean": (parse_float(left["sheaf_llps_prior"]) + parse_float(right["sheaf_llps_prior"])) / 2.0,
        "disorder_mean": (parse_float(left["sheaf_disorder_prior"]) + parse_float(right["sheaf_disorder_prior"])) / 2.0,
        "low_complexity_mean": (parse_float(left["sheaf_low_complexity_prior"]) + parse_float(right["sheaf_low_complexity_prior"])) / 2.0,
        "rna_mean": (parse_float(left["sheaf_rna_binding_prior"]) + parse_float(right["sheaf_rna_binding_prior"])) / 2.0,
        "mutation_any": 1.0 if (left["is_mutated_site"] == "1" or right["is_mutated_site"] == "1") else 0.0,
        "pathogenic_any": 1.0 if (left["is_pathogenic_site"] == "1" or right["is_pathogenic_site"] == "1") else 0.0,
        "charge_complement": 1.0 if int(float(left["aa_charge_sign"])) * int(float(right["aa_charge_sign"])) < 0 else 0.0,
        "aromatic_pair": 1.0 if (left["aa_is_aromatic"] == "1" and right["aa_is_aromatic"] == "1") else 0.0,
    }


def score_edge(edge_type: str, strength: float, left: dict[str, str], right: dict[str, str]) -> float:
    features = base_feature_bundle(left, right)
    if edge_type == "backbone":
        return 0.96
    if edge_type == "local_skip":
        return clamp(0.80 + 0.10 * strength + 0.04 * features["disorder_mean"])
    if edge_type == "spatial_contact":
        return clamp(
            0.38
            + 0.36 * strength
            + 0.10 * features["llps_mean"]
            + 0.08 * features["disorder_mean"]
            + 0.06 * features["charge_complement"]
            + 0.05 * features["aromatic_pair"]
            + 0.04 * features["low_complexity_mean"]
        )
    if edge_type == "ctd_contact":
        return clamp(
            0.42
            + 0.38 * strength
            + 0.12 * features["llps_mean"]
            + 0.10 * features["disorder_mean"]
            + 0.08 * features["low_complexity_mean"]
            + 0.06 * features["aromatic_pair"]
            + 0.04 * features["mutation_any"]
        )
    if edge_type == "panel_contact":
        return clamp(
            0.44
            + 0.30 * strength
            + 0.10 * features["mutation_any"]
            + 0.08 * features["pathogenic_any"]
            + 0.05 * features["llps_mean"]
            + 0.05 * features["charge_complement"]
        )
    raise ValueError(edge_type)


def initialize_edge_record(
    manifest: dict[str, str],
    left: dict[str, str],
    right: dict[str, str],
    distance_value: float,
) -> dict[str, Any]:
    start = int(left["residue_index"])
    end = int(right["residue_index"])
    return {
        "accession": left["accession"],
        "gene_name": left["gene_name"],
        "protein_name": left["protein_name"],
        "construct_id": manifest["construct_id"],
        "variant_notation": left["variant_notation"],
        "trajectory_id": manifest["trajectory_id"],
        "frame_id": manifest["frame_id"],
        "frame_label": manifest["frame_label"],
        "condition_id": manifest["condition_id"],
        "condition_label": manifest["condition_label"],
        "time_min": manifest["time_min"],
        "edge_id": f"{manifest['trajectory_id']}:{manifest['frame_id']}:{start}-{end}",
        "source_node_id": left["node_id"],
        "target_node_id": right["node_id"],
        "source_residue_index": left["residue_index"],
        "target_residue_index": right["residue_index"],
        "source_residue_aa": left["node_residue_aa"],
        "target_residue_aa": right["node_residue_aa"],
        "sequence_separation": str(end - start),
        "edge_span_class": edge_span_class(end - start),
        "region_context": pair_region_context(left, right),
        "edge_types": set(),
        "pair_charge_pattern": charge_pattern(left, right),
        "pair_distance": format_float(distance_value),
        "pair_mutation_flag": "1" if (left["is_mutated_site"] == "1" or right["is_mutated_site"] == "1") else "0",
        "pair_pathogenic_flag": "1" if (left["is_pathogenic_site"] == "1" or right["is_pathogenic_site"] == "1") else "0",
        "pair_panel_context_flag": "1" if (start in PANEL_POSITIONS or end in PANEL_POSITIONS) else "0",
        "combined_edge_score": 0.0,
        "score_backbone": 0.0,
        "score_local_skip": 0.0,
        "score_spatial_contact": 0.0,
        "score_ctd_contact": 0.0,
        "score_panel_contact": 0.0,
    }


def update_edge_record(record: dict[str, Any], edge_type: str, score: float) -> None:
    record["edge_types"].add(edge_type)
    record["combined_edge_score"] = max(float(record["combined_edge_score"]), score)
    record[f"score_{edge_type}"] = max(float(record[f"score_{edge_type}"]), score)


def finalize_edge_record(record: dict[str, Any]) -> dict[str, Any]:
    score = clamp(float(record["combined_edge_score"]))
    record["edge_types"] = "|".join(sorted(record["edge_types"]))
    record["combined_edge_score"] = format_float(score, 3)
    record["score_backbone"] = format_float(float(record["score_backbone"]), 3)
    record["score_local_skip"] = format_float(float(record["score_local_skip"]), 3)
    record["score_spatial_contact"] = format_float(float(record["score_spatial_contact"]), 3)
    record["score_ctd_contact"] = format_float(float(record["score_ctd_contact"]), 3)
    record["score_panel_contact"] = format_float(float(record["score_panel_contact"]), 3)
    record["filtration_value"] = format_float(filtration_from_score(score), 2)
    record["edge_weight"] = format_float(clamp(0.55 + 0.45 * score), 3)
    return record


def select_central_chain(
    frame_xyz_ang: np.ndarray,
    candidate_chain_atom_indices: list[tuple[int, np.ndarray]],
) -> tuple[int, np.ndarray, float]:
    global_com = frame_xyz_ang.mean(axis=0)
    distances = []
    for chain_index, atom_indices in candidate_chain_atom_indices:
        chain_com = frame_xyz_ang[atom_indices].mean(axis=0)
        distances.append((chain_index, chain_com, distance(chain_com, global_com)))
    chain_index, chain_com, chain_distance = min(distances, key=lambda item: item[2])
    return chain_index, chain_com, chain_distance


def build_frame_nodes(
    manifest: dict[str, Any],
    construct_nodes: dict[int, dict[str, str]],
    selected_chain_coords_ang: np.ndarray,
    frame_xyz_ang: np.ndarray,
    frame_chain_ids: np.ndarray,
    selected_chain_index: int,
    residue_indices: list[int],
    density_cutoff: float,
) -> list[dict[str, Any]]:
    global_com = frame_xyz_ang.mean(axis=0)
    radial_distances = [distance(coord, global_com) for coord in selected_chain_coords_ang]
    max_radial = max(radial_distances) if radial_distances else 1.0

    rows: list[dict[str, Any]] = []
    for local_index, residue_index in enumerate(residue_indices):
        coord = selected_chain_coords_ang[local_index]
        deltas = frame_xyz_ang - coord
        dists = np.linalg.norm(deltas, axis=1)
        neighbor_mask = (dists <= density_cutoff) & (dists > 1e-6)
        neighbor_count = int(neighbor_mask.sum())
        interchain_neighbors = int(np.sum(frame_chain_ids[neighbor_mask] != selected_chain_index))

        base = dict(construct_nodes[residue_index])
        base["trajectory_id"] = manifest["trajectory_id"]
        base["frame_id"] = manifest["frame_id"]
        base["frame_label"] = manifest["frame_label"]
        base["condition_id"] = manifest["condition_id"]
        base["condition_label"] = manifest["condition_label"]
        base["time_min"] = manifest["time_min"]
        base["coord_x"] = format_float(float(coord[0]))
        base["coord_y"] = format_float(float(coord[1]))
        base["coord_z"] = format_float(float(coord[2]))
        base["coord_local_density"] = format_float(clamp(neighbor_count / 32.0))
        base["coord_burial_index"] = format_float(clamp(1.0 - (radial_distances[local_index] / max(max_radial, 1e-6))))
        base["coord_ctd_neighbor_fraction"] = format_float(interchain_neighbors / max(neighbor_count, 1))
        rows.append(base)

    return rows


def build_frame_edges(
    manifest: dict[str, Any],
    construct_nodes: dict[int, dict[str, str]],
    selected_chain_coords_ang: np.ndarray,
    residue_indices: list[int],
    contact_cutoff: float,
) -> list[dict[str, Any]]:
    coord_map = {
        residue_index: selected_chain_coords_ang[offset]
        for offset, residue_index in enumerate(residue_indices)
    }
    pair_records: dict[tuple[int, int], dict[str, Any]] = {}

    def add_edge(start: int, end: int, edge_type: str, distance_value: float, strength: float) -> None:
        left = construct_nodes[start]
        right = construct_nodes[end]
        key_pair = (start, end)
        record = pair_records.get(key_pair)
        if record is None:
            record = initialize_edge_record(manifest, left, right, distance_value)
            pair_records[key_pair] = record
        score = score_edge(edge_type, strength, left, right)
        update_edge_record(record, edge_type, score)

    for index, start in enumerate(residue_indices):
        left_coord = coord_map[start]
        if start + 1 in coord_map:
            add_edge(start, start + 1, "backbone", distance(left_coord, coord_map[start + 1]), 1.0)
        if start + 2 in coord_map:
            add_edge(start, start + 2, "local_skip", distance(left_coord, coord_map[start + 2]), 0.9)

        for end in residue_indices[index + 1:]:
            separation = end - start
            if separation < 3:
                continue
            distance_value = distance(left_coord, coord_map[end])
            if distance_value > contact_cutoff:
                continue
            strength = contact_strength(distance_value, contact_cutoff)
            add_edge(start, end, "spatial_contact", distance_value, strength)
            if construct_nodes[start]["is_ctd_lcd"] == "1" and construct_nodes[end]["is_ctd_lcd"] == "1":
                add_edge(start, end, "ctd_contact", distance_value, strength)
            if start in PANEL_POSITIONS or end in PANEL_POSITIONS:
                add_edge(start, end, "panel_contact", distance_value, strength)

    return [finalize_edge_record(record) for record in pair_records.values()]
