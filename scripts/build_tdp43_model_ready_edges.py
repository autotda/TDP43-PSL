from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any


PROCESSED_DIR = Path(__file__).resolve().parents[1] / "results/processed"
OUTPUT_FILE = PROCESSED_DIR / "tdp43_model_ready_edges.csv"
PANEL_POSITIONS = (315, 331, 337, 343)
FILTRATION_BINS = (
    (0.90, 0.10),
    (0.80, 0.20),
    (0.70, 0.35),
    (0.60, 0.50),
    (0.50, 0.65),
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def as_bool(value: str) -> bool:
    return value == "1"


def as_float(value: str) -> float:
    return float(value) if value else 0.0


def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, value))


def bin_filtration(score: float) -> float:
    for threshold, filtration in FILTRATION_BINS:
        if score >= threshold:
            return filtration
    return 0.80


def combine_scores(existing: float, candidate: float) -> float:
    return 1.0 - ((1.0 - existing) * (1.0 - candidate))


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
    if as_bool(node["is_ctd_lcd"]):
        return "CTD_LCD"
    if as_bool(node["is_disordered"]):
        return "IDR"
    return "other"


def pair_region_context(left: dict[str, str], right: dict[str, str]) -> str:
    left_region = primary_region(left)
    right_region = primary_region(right)
    if left_region == right_region:
        return left_region
    return "|".join(sorted({left_region, right_region}))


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


def score_features(left: dict[str, str], right: dict[str, str]) -> dict[str, float]:
    charge_left = as_float(left["sheaf_charge"])
    charge_right = as_float(right["sheaf_charge"])
    hydropathy_left = as_float(left["sheaf_hydropathy"])
    hydropathy_right = as_float(right["sheaf_hydropathy"])
    llps_mean = (as_float(left["sheaf_llps_prior"]) + as_float(right["sheaf_llps_prior"])) / 2.0
    disorder_mean = (as_float(left["sheaf_disorder_prior"]) + as_float(right["sheaf_disorder_prior"])) / 2.0
    low_complexity_mean = (as_float(left["sheaf_low_complexity_prior"]) + as_float(right["sheaf_low_complexity_prior"])) / 2.0
    rna_mean = (as_float(left["sheaf_rna_binding_prior"]) + as_float(right["sheaf_rna_binding_prior"])) / 2.0
    structure_mean = (as_float(left["sheaf_structure_confidence"]) + as_float(right["sheaf_structure_confidence"])) / 2.0
    mutation_any = 1.0 if (as_bool(left["is_mutated_site"]) or as_bool(right["is_mutated_site"])) else 0.0
    pathogenic_any = 1.0 if (as_bool(left["is_pathogenic_site"]) or as_bool(right["is_pathogenic_site"])) else 0.0
    charge_complement = 1.0 if charge_left * charge_right < 0 else 0.0
    aromatic_pair = 1.0 if (left["aa_is_aromatic"] == "1" and right["aa_is_aromatic"] == "1") else 0.0
    hydrophobic_pair = 1.0 if (left["aa_is_hydrophobic"] == "1" and right["aa_is_hydrophobic"] == "1") else 0.0
    gly_or_pro = 1.0 if any(node[key] == "1" for node in (left, right) for key in ("aa_is_gly", "aa_is_pro")) else 0.0
    hydropathy_similarity = clamp(1.0 - abs(hydropathy_left - hydropathy_right) / 9.0)
    same_functional_region = 1.0 if pair_region_context(left, right) in {"RRM1", "RRM2", "CTD_LCD", "NLS", "NES"} else 0.0
    return {
        "llps_mean": llps_mean,
        "disorder_mean": disorder_mean,
        "low_complexity_mean": low_complexity_mean,
        "rna_mean": rna_mean,
        "structure_mean": structure_mean,
        "mutation_any": mutation_any,
        "pathogenic_any": pathogenic_any,
        "charge_complement": charge_complement,
        "aromatic_pair": aromatic_pair,
        "hydrophobic_pair": hydrophobic_pair,
        "gly_or_pro": gly_or_pro,
        "hydropathy_similarity": hydropathy_similarity,
        "same_functional_region": same_functional_region,
    }


def score_candidate(
    edge_type: str,
    left: dict[str, str],
    right: dict[str, str],
    sequence_separation: int,
    features: dict[str, float],
) -> float:
    if edge_type == "backbone":
        return 0.96
    if edge_type == "local_skip":
        return clamp(0.80 + 0.06 * features["same_functional_region"] + 0.04 * features["hydropathy_similarity"])
    if edge_type == "region_window":
        return clamp(
            0.44
            + 0.12 * features["same_functional_region"]
            + 0.10 * features["rna_mean"]
            + 0.10 * features["llps_mean"]
            + 0.10 * features["disorder_mean"]
            + 0.08 * features["charge_complement"]
            + 0.06 * features["aromatic_pair"]
            + 0.05 * features["structure_mean"]
            + 0.03 * (1.0 if sequence_separation <= 5 else 0.0)
        )
    if edge_type == "panel_context":
        return clamp(
            0.48
            + 0.12 * features["mutation_any"]
            + 0.10 * features["pathogenic_any"]
            + 0.10 * features["llps_mean"]
            + 0.08 * features["disorder_mean"]
            + 0.08 * features["hydropathy_similarity"]
            + 0.06 * features["charge_complement"]
            + 0.05 * (1.0 if sequence_separation <= 8 else 0.0)
        )
    if edge_type == "ctd_affinity":
        return clamp(
            0.34
            + 0.18 * features["llps_mean"]
            + 0.16 * features["disorder_mean"]
            + 0.12 * features["low_complexity_mean"]
            + 0.08 * features["aromatic_pair"]
            + 0.07 * features["charge_complement"]
            + 0.05 * features["hydrophobic_pair"]
            + 0.05 * features["gly_or_pro"]
            + 0.04 * features["mutation_any"]
        )
    raise ValueError(f"Unsupported edge_type: {edge_type}")


def supporting_channels(edge_type: str, left: dict[str, str], right: dict[str, str]) -> set[str]:
    channels = {"AlphaFoldDB", "sequence"}
    if as_bool(left["is_pdb_covered"]) and as_bool(right["is_pdb_covered"]):
        channels.add("PDB")
    if edge_type in {"region_window", "panel_context"}:
        channels.add("UniProt")
    if edge_type in {"panel_context", "ctd_affinity"} and (
        as_bool(left["is_phasepro_region"]) or as_bool(right["is_phasepro_region"])
    ):
        channels.add("PhaSePro")
    if edge_type in {"panel_context", "ctd_affinity"} and (
        as_bool(left["is_disprot_condensate"]) or as_bool(right["is_disprot_condensate"])
    ):
        channels.add("DisProt")
    if edge_type == "panel_context" and (
        as_bool(left["is_pathogenic_site"]) or as_bool(right["is_pathogenic_site"])
    ):
        channels.add("ClinVar")
    return channels


def select_structure_ids(
    structure_rows: list[dict[str, str]],
    start: int,
    end: int,
) -> list[str]:
    ranked_rows: list[tuple[int, int, int, str]] = []
    alphafold_id = ""
    for row in structure_rows:
        row_start = int(row["uniprot_start"])
        row_end = int(row["uniprot_end"])
        if row_start <= start and row_end >= end:
            priority = {"tier1": 1, "tier2": 2, "tier3": 3}.get(row["phase4_priority"], 9)
            coverage_length = int(row["coverage_length"])
            ranked_rows.append((priority, coverage_length, 0 if row["database"] == "PDB" else 1, row["structure_id"]))
            if row["database"] == "AlphaFoldDB":
                alphafold_id = row["structure_id"]
    ranked_rows.sort()
    selected = [structure_id for _, _, _, structure_id in ranked_rows[:5]]
    if alphafold_id and alphafold_id not in selected:
        selected.append(alphafold_id)
    return selected[:6]


def select_conformer_ids(
    conformer_rows: list[dict[str, str]],
    start: int,
    end: int,
) -> list[str]:
    ranked_rows: list[tuple[int, int, str]] = []
    for row in conformer_rows:
        row_start = int(row["region_start"])
        row_end = int(row["region_end"])
        if row_start <= start and row_end >= end:
            priority = {"tier1": 1, "tier2": 2, "tier3": 3}.get(row["priority"], 9)
            coverage_length = row_end - row_start + 1
            ranked_rows.append((priority, coverage_length, row["conformer_id"]))
    ranked_rows.sort()
    return [conformer_id for _, _, conformer_id in ranked_rows[:3]]


def initialize_record(
    construct_id: str,
    variant_notation: str,
    left: dict[str, str],
    right: dict[str, str],
) -> dict[str, Any]:
    start = int(left["residue_index"])
    end = int(right["residue_index"])
    return {
        "accession": left["accession"],
        "gene_name": left["gene_name"],
        "protein_name": left["protein_name"],
        "construct_id": construct_id,
        "variant_notation": variant_notation,
        "edge_id": f"{construct_id}:{start}-{end}",
        "source_node_id": left["node_id"],
        "target_node_id": right["node_id"],
        "source_residue_index": left["residue_index"],
        "target_residue_index": right["residue_index"],
        "source_residue_aa": left["node_residue_aa"],
        "target_residue_aa": right["node_residue_aa"],
        "sequence_separation": end - start,
        "edge_span_class": edge_span_class(end - start),
        "region_context": pair_region_context(left, right),
        "edge_types": set(),
        "support_channels": set(),
        "supporting_structure_ids": [],
        "supporting_conformer_ids": [],
        "pair_charge_pattern": charge_pattern(left, right),
        "pair_hydropathy_delta": abs(as_float(left["sheaf_hydropathy"]) - as_float(right["sheaf_hydropathy"])),
        "pair_llps_prior_mean": 0.0,
        "pair_disorder_prior_mean": 0.0,
        "pair_low_complexity_prior_mean": 0.0,
        "pair_rna_binding_prior_mean": 0.0,
        "pair_structure_confidence_mean": 0.0,
        "pair_mutation_flag": "0",
        "pair_pathogenic_flag": "0",
        "pair_panel_context_flag": "0",
        "combined_edge_score": 0.0,
        "score_backbone": 0.0,
        "score_local_skip": 0.0,
        "score_region_window": 0.0,
        "score_panel_context": 0.0,
        "score_ctd_affinity": 0.0,
    }


def update_record(
    record: dict[str, Any],
    edge_type: str,
    score: float,
    features: dict[str, float],
    channels: set[str],
) -> None:
    record["edge_types"].add(edge_type)
    record["support_channels"].update(channels)
    record["combined_edge_score"] = combine_scores(float(record["combined_edge_score"]), score)
    score_column = f"score_{edge_type}"
    record[score_column] = max(float(record[score_column]), score)
    record["pair_llps_prior_mean"] = max(float(record["pair_llps_prior_mean"]), features["llps_mean"])
    record["pair_disorder_prior_mean"] = max(float(record["pair_disorder_prior_mean"]), features["disorder_mean"])
    record["pair_low_complexity_prior_mean"] = max(float(record["pair_low_complexity_prior_mean"]), features["low_complexity_mean"])
    record["pair_rna_binding_prior_mean"] = max(float(record["pair_rna_binding_prior_mean"]), features["rna_mean"])
    record["pair_structure_confidence_mean"] = max(float(record["pair_structure_confidence_mean"]), features["structure_mean"])
    if features["mutation_any"] > 0:
        record["pair_mutation_flag"] = "1"
    if features["pathogenic_any"] > 0:
        record["pair_pathogenic_flag"] = "1"
    if edge_type == "panel_context":
        record["pair_panel_context_flag"] = "1"


def functional_window_allowed(left: dict[str, str], right: dict[str, str]) -> bool:
    if left["is_rrm"] == "1" and right["is_rrm"] == "1":
        return True
    if left["is_ctd_lcd"] == "1" and right["is_ctd_lcd"] == "1":
        return True
    if left["is_nls"] == "1" and right["is_nls"] == "1":
        return True
    if left["is_nes"] == "1" and right["is_nes"] == "1":
        return True
    return False


def ctd_affinity_allowed(left: dict[str, str], right: dict[str, str], features: dict[str, float]) -> bool:
    if not (left["is_ctd_lcd"] == "1" and right["is_ctd_lcd"] == "1"):
        return False
    if features["llps_mean"] < 0.5 and features["disorder_mean"] < 0.5:
        return False
    if not (
        features["aromatic_pair"] > 0
        or features["charge_complement"] > 0
        or features["hydrophobic_pair"] > 0
        or features["gly_or_pro"] > 0
    ):
        return False
    return True


def finalize_record(
    record: dict[str, Any],
    structure_rows: list[dict[str, str]],
    conformer_rows: list[dict[str, str]],
) -> dict[str, Any]:
    start = int(record["source_residue_index"])
    end = int(record["target_residue_index"])
    supporting_structure_ids = select_structure_ids(structure_rows, start, end)
    supporting_conformer_ids = select_conformer_ids(conformer_rows, start, end)
    combined_score = clamp(float(record["combined_edge_score"]))
    filtration_value = bin_filtration(combined_score)
    edge_weight = clamp(0.55 + 0.45 * combined_score)
    record["supporting_structure_ids"] = "|".join(supporting_structure_ids)
    record["supporting_conformer_ids"] = "|".join(supporting_conformer_ids)
    record["support_source_count"] = str(len(record["support_channels"]))
    record["structure_support_count"] = str(len(supporting_structure_ids))
    record["conformer_support_count"] = str(len(supporting_conformer_ids))
    record["edge_types"] = "|".join(sorted(record["edge_types"]))
    record["support_channels"] = "|".join(sorted(record["support_channels"]))
    record["combined_edge_score"] = f"{combined_score:.3f}"
    record["pair_hydropathy_delta"] = f"{float(record['pair_hydropathy_delta']):.3f}"
    record["pair_llps_prior_mean"] = f"{float(record['pair_llps_prior_mean']):.3f}"
    record["pair_disorder_prior_mean"] = f"{float(record['pair_disorder_prior_mean']):.3f}"
    record["pair_low_complexity_prior_mean"] = f"{float(record['pair_low_complexity_prior_mean']):.3f}"
    record["pair_rna_binding_prior_mean"] = f"{float(record['pair_rna_binding_prior_mean']):.3f}"
    record["pair_structure_confidence_mean"] = f"{float(record['pair_structure_confidence_mean']):.3f}"
    record["score_backbone"] = f"{float(record['score_backbone']):.3f}"
    record["score_local_skip"] = f"{float(record['score_local_skip']):.3f}"
    record["score_region_window"] = f"{float(record['score_region_window']):.3f}"
    record["score_panel_context"] = f"{float(record['score_panel_context']):.3f}"
    record["score_ctd_affinity"] = f"{float(record['score_ctd_affinity']):.3f}"
    record["filtration_value"] = f"{filtration_value:.2f}"
    record["edge_weight"] = f"{edge_weight:.3f}"
    record["reference_state_hint"] = (
        "ctd_condensate_relevant" if "CTD_LCD" in record["region_context"] and int(record["sequence_separation"]) >= 9 else "monomer_local_reference"
    )
    record["inclusion_reason"] = " ; ".join(
        [
            f"edge_types={record['edge_types']}",
            f"score={record['combined_edge_score']}",
            f"support={record['support_channels']}",
        ]
    )
    return record


def build_rows(
    node_rows: list[dict[str, str]],
    structure_rows: list[dict[str, str]],
    conformer_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    nodes_by_construct: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    variant_by_construct: dict[str, str] = {}
    for row in node_rows:
        construct_id = row["construct_id"]
        position = int(row["residue_index"])
        nodes_by_construct[construct_id][position] = row
        variant_by_construct.setdefault(construct_id, row["variant_notation"])

    structures_by_accession: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in structure_rows:
        structures_by_accession[row["accession"]].append(row)

    conformers_by_construct: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in conformer_rows:
        conformers_by_construct[row["construct_id"]].append(row)

    output_rows: list[dict[str, Any]] = []
    for construct_id, node_map in nodes_by_construct.items():
        ordered_positions = sorted(node_map)
        pair_records: dict[tuple[int, int], dict[str, Any]] = {}
        accession = node_map[ordered_positions[0]]["accession"]
        construct_structures = structures_by_accession[accession]
        construct_conformers = conformers_by_construct[construct_id]

        def add_candidate(start: int, end: int, edge_type: str) -> None:
            left = node_map[start]
            right = node_map[end]
            features = score_features(left, right)
            score = score_candidate(edge_type, left, right, end - start, features)
            threshold = 0.40 if edge_type in {"region_window", "panel_context"} else 0.50
            if edge_type == "ctd_affinity" and not ctd_affinity_allowed(left, right, features):
                return
            if edge_type == "region_window" and not functional_window_allowed(left, right):
                return
            if score < threshold:
                return
            key = (start, end)
            record = pair_records.get(key)
            if record is None:
                record = initialize_record(construct_id, variant_by_construct[construct_id], left, right)
                pair_records[key] = record
            channels = supporting_channels(edge_type, left, right)
            update_record(record, edge_type, score, features, channels)

        for start in ordered_positions:
            if start + 1 in node_map:
                add_candidate(start, start + 1, "backbone")
            if start + 2 in node_map:
                add_candidate(start, start + 2, "local_skip")
            for separation in range(3, 9):
                end = start + separation
                if end in node_map:
                    add_candidate(start, end, "region_window")

        for panel_position in PANEL_POSITIONS:
            if panel_position not in node_map:
                continue
            for end in range(max(1, panel_position - 12), min(max(ordered_positions), panel_position + 12) + 1):
                start = min(panel_position, end)
                finish = max(panel_position, end)
                if start == finish or finish - start < 3:
                    continue
                if start in node_map and finish in node_map:
                    add_candidate(start, finish, "panel_context")

        for start in range(267, 415):
            if start not in node_map:
                continue
            for end in range(start + 9, min(414, start + 24) + 1):
                if end in node_map:
                    add_candidate(start, end, "ctd_affinity")

        finalized_rows = [
            finalize_record(record, construct_structures, construct_conformers)
            for _, record in sorted(pair_records.items())
        ]
        output_rows.extend(finalized_rows)

    return output_rows


def main() -> None:
    node_rows = read_csv(PROCESSED_DIR / "tdp43_model_ready_nodes.csv")
    structure_rows = read_csv(PROCESSED_DIR / "tdp43_structure_manifest.csv")
    conformer_rows = read_csv(PROCESSED_DIR / "tdp43_conformer_manifest.csv")

    output_rows = build_rows(node_rows, structure_rows, conformer_rows)
    fieldnames = list(output_rows[0].keys())
    write_csv(OUTPUT_FILE, fieldnames, output_rows)
    print(f"Wrote: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
