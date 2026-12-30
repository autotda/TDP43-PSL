from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


PROCESSED_DIR = Path(__file__).resolve().parents[1] / "results/processed"
OUTPUT_FILE = PROCESSED_DIR / "tdp43_residue_annotation_table.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def pipe_join(values: set[str]) -> str:
    filtered = sorted(value for value in values if value)
    return "|".join(filtered)


def parse_json_object(raw_text: str) -> Any:
    if not raw_text:
        return {}
    return json.loads(raw_text)


def parse_pmid_text(raw_text: str) -> set[str]:
    if not raw_text:
        return set()
    return {item for item in raw_text.split("|") if item}


def in_range(position: int, start_text: str, end_text: str) -> bool:
    if not start_text or not end_text:
        return False
    return int(start_text) <= position <= int(end_text)


def init_residue_rows(base_row: dict[str, str]) -> list[dict[str, Any]]:
    sequence = base_row["sequence"]
    rows = []
    for index, residue in enumerate(sequence, start=1):
        rows.append(
            {
                "accession": base_row["accession"],
                "entry_name": base_row["entry_name"],
                "gene_name": base_row["gene_name"],
                "protein_name": base_row["protein_name"],
                "organism": base_row["organism"],
                "reviewed_status": base_row["reviewed_status"],
                "residue_index": str(index),
                "residue_aa": residue,
                "_source_databases": set(),
                "_uniprot_chain": set(),
                "_uniprot_domains": set(),
                "_uniprot_regions": set(),
                "_uniprot_motifs": set(),
                "_uniprot_compositional_bias": set(),
                "_uniprot_ptms": set(),
                "_uniprot_natural_variants": set(),
                "_uniprot_feature_xrefs": set(),
                "_uniprot_feature_pmids": set(),
                "_uniprot_variant_seed": set(),
                "_uniprot_variant_dbsnp": set(),
                "_disprot_terms": set(),
                "_disprot_namespaces": set(),
                "_disprot_feature_labels": set(),
                "_disprot_pmids": set(),
                "_phasepro_regions": set(),
                "_phasepro_variants": set(),
                "_phasepro_pmids": set(),
                "_clinvar_ids": set(),
                "_clinvar_labels": set(),
                "_clinvar_significance": set(),
                "_clinvar_review_status": set(),
                "_clinvar_traits": set(),
                "_alphafold_confidence": "",
                "_alphafold_plddt": "",
                "_pdb_ids": set(),
                "_pdb_methods": set(),
                "_pdb_titles": set(),
                "_pdb_span_count": 0,
            }
        )
    return rows


def apply_uniprot_features(rows: list[dict[str, Any]], feature_rows: list[dict[str, str]]) -> None:
    for feature in feature_rows:
        start = feature["start"]
        end = feature["end"]
        if not start or not end:
            continue

        description = feature["description"]
        feature_group = feature["feature_group"]
        feature_xref_ids = {item for item in feature["feature_xref_ids"].split("|") if item}
        pmids = parse_pmid_text(feature["pubmed_ids"])

        for position in range(int(start), int(end) + 1):
            residue = rows[position - 1]
            residue["_source_databases"].add("UniProt")
            residue["_uniprot_feature_xrefs"].update(feature_xref_ids)
            residue["_uniprot_feature_pmids"].update(pmids)

            if feature_group == "chain":
                residue["_uniprot_chain"].add(description)
            elif feature_group == "domain":
                residue["_uniprot_domains"].add(description)
            elif feature_group == "region":
                residue["_uniprot_regions"].add(description)
            elif feature_group == "motif":
                residue["_uniprot_motifs"].add(description)
            elif feature_group == "compositional_bias":
                residue["_uniprot_compositional_bias"].add(description)
            elif feature_group == "ptm":
                residue["_uniprot_ptms"].add(description)
            elif feature_group == "natural_variant":
                alt = feature["alternative_sequence"]
                notation = f"{feature['original_sequence']}{start}{alt}" if alt else description
                residue["_uniprot_natural_variants"].add(notation)


def apply_variant_seed(rows: list[dict[str, Any]], variant_rows: list[dict[str, str]]) -> None:
    for variant in variant_rows:
        position_text = variant["position"]
        if not position_text:
            continue
        residue = rows[int(position_text) - 1]
        residue["_source_databases"].add("UniProt")
        residue["_uniprot_variant_seed"].add(variant["variant_notation"])
        residue["_uniprot_variant_dbsnp"].update(item for item in variant["dbsnp_ids"].split("|") if item)
        residue["_uniprot_feature_pmids"].update(parse_pmid_text(variant["pubmed_ids"]))


def apply_external_map(rows: list[dict[str, Any]], mapping_rows: list[dict[str, str]]) -> None:
    for mapping in mapping_rows:
        database = mapping["database"]
        record_type = mapping["record_type"]
        start = mapping["start"]
        end = mapping["end"]
        position_text = mapping["position"]

        covered_positions: list[int] = []
        if record_type == "variant" and start and end and start != end:
            covered_positions = list(range(int(start), int(end) + 1))
        elif position_text:
            covered_positions = [int(position_text)]
        elif start and end:
            covered_positions = list(range(int(start), int(end) + 1))
        else:
            continue

        extra = parse_json_object(mapping["extra_json"])
        for position in covered_positions:
            residue = rows[position - 1]
            residue["_source_databases"].add(database)

            if database == "AlphaFoldDB" and record_type == "residue_confidence":
                residue["_alphafold_confidence"] = mapping["label"]
                plddt = extra.get("plddt", "")
                residue["_alphafold_plddt"] = f"{float(plddt):.2f}" if plddt != "" else ""
                continue

            if database == "PDB" and record_type == "chain_span":
                residue["_pdb_ids"].add(mapping["database_id"])
                residue["_pdb_methods"].add(mapping["annotation"])
                residue["_pdb_titles"].add(mapping["label"])
                residue["_pdb_span_count"] += 1
                continue

            if database == "DisProt":
                if record_type == "region":
                    residue["_disprot_terms"].add(mapping["label"])
                    residue["_disprot_namespaces"].add(mapping["annotation"])
                    if mapping["evidence_source"] == "pmid" or mapping["evidence_source"] == "PMID":
                        residue["_disprot_pmids"].update(parse_pmid_text(mapping["evidence_id"]))
                elif record_type == "feature":
                    residue["_disprot_feature_labels"].add(mapping["label"])
                continue

            if database == "PhaSePro":
                if record_type == "region":
                    residue["_phasepro_regions"].add(mapping["label"])
                    residue["_phasepro_pmids"].update(parse_pmid_text(mapping["evidence_id"]))
                elif record_type == "variant":
                    residue["_phasepro_variants"].add(mapping["label"])
                    residue["_phasepro_pmids"].update(parse_pmid_text(mapping["evidence_id"]))
                continue

            if database == "ClinVar" and record_type == "variant":
                residue["_clinvar_ids"].add(mapping["database_id"])
                residue["_clinvar_labels"].add(mapping["label"])
                residue["_clinvar_significance"].add(mapping["annotation"])
                residue["_clinvar_review_status"].add(mapping["evidence_method"])
                if mapping["note"]:
                    residue["_clinvar_traits"].add(mapping["note"])


def build_output_rows(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    output_rows = []
    for residue in rows:
        is_disordered = (
            any("disordered" in item.lower() for item in residue["_uniprot_regions"])
            or any("disorder" in item.lower() for item in residue["_disprot_terms"])
        )
        is_low_complexity = (
            any("low complexity" in item.lower() for item in residue["_uniprot_compositional_bias"])
            or any("low complexity" in item.lower() for item in residue["_phasepro_regions"])
            or any("prion-like" in item.lower() for item in residue["_phasepro_regions"])
        )
        is_rrm = any("rrm" in item.lower() for item in residue["_uniprot_domains"])

        output_rows.append(
            {
                "accession": residue["accession"],
                "entry_name": residue["entry_name"],
                "gene_name": residue["gene_name"],
                "protein_name": residue["protein_name"],
                "organism": residue["organism"],
                "reviewed_status": residue["reviewed_status"],
                "residue_index": residue["residue_index"],
                "residue_aa": residue["residue_aa"],
                "source_databases": pipe_join(residue["_source_databases"]),
                "database_support_count": str(len(residue["_source_databases"])),
                "uniprot_chain": pipe_join(residue["_uniprot_chain"]),
                "uniprot_domains": pipe_join(residue["_uniprot_domains"]),
                "uniprot_regions": pipe_join(residue["_uniprot_regions"]),
                "uniprot_motifs": pipe_join(residue["_uniprot_motifs"]),
                "uniprot_compositional_bias": pipe_join(residue["_uniprot_compositional_bias"]),
                "uniprot_ptms": pipe_join(residue["_uniprot_ptms"]),
                "uniprot_natural_variants": pipe_join(residue["_uniprot_natural_variants"]),
                "uniprot_variant_seed": pipe_join(residue["_uniprot_variant_seed"]),
                "uniprot_variant_dbsnp": pipe_join(residue["_uniprot_variant_dbsnp"]),
                "uniprot_feature_xrefs": pipe_join(residue["_uniprot_feature_xrefs"]),
                "uniprot_feature_pmids": pipe_join(residue["_uniprot_feature_pmids"]),
                "disprot_terms": pipe_join(residue["_disprot_terms"]),
                "disprot_namespaces": pipe_join(residue["_disprot_namespaces"]),
                "disprot_feature_labels": pipe_join(residue["_disprot_feature_labels"]),
                "disprot_pmids": pipe_join(residue["_disprot_pmids"]),
                "phasepro_regions": pipe_join(residue["_phasepro_regions"]),
                "phasepro_variants": pipe_join(residue["_phasepro_variants"]),
                "phasepro_pmids": pipe_join(residue["_phasepro_pmids"]),
                "clinvar_ids": pipe_join(residue["_clinvar_ids"]),
                "clinvar_labels": pipe_join(residue["_clinvar_labels"]),
                "clinvar_significance": pipe_join(residue["_clinvar_significance"]),
                "clinvar_review_status": pipe_join(residue["_clinvar_review_status"]),
                "clinvar_traits": pipe_join(residue["_clinvar_traits"]),
                "alphafold_plddt": residue["_alphafold_plddt"],
                "alphafold_confidence": residue["_alphafold_confidence"],
                "pdb_ids": pipe_join(residue["_pdb_ids"]),
                "pdb_methods": pipe_join(residue["_pdb_methods"]),
                "pdb_titles": pipe_join(residue["_pdb_titles"]),
                "pdb_span_count": str(residue["_pdb_span_count"]),
                "is_disordered": "1" if is_disordered else "0",
                "is_low_complexity": "1" if is_low_complexity else "0",
                "is_rrm": "1" if is_rrm else "0",
                "is_pdb_covered": "1" if residue["_pdb_ids"] else "0",
                "has_uniprot_variant": "1" if residue["_uniprot_variant_seed"] else "0",
                "has_phasepro_variant": "1" if residue["_phasepro_variants"] else "0",
                "has_clinvar_variant": "1" if residue["_clinvar_ids"] else "0",
            }
        )
    return output_rows


def main() -> None:
    base_rows = read_csv(PROCESSED_DIR / "tdp43_base.csv")
    feature_rows = read_csv(PROCESSED_DIR / "tdp43_uniprot_features.csv")
    variant_rows = read_csv(PROCESSED_DIR / "tdp43_variant_seed.csv")
    external_rows = read_csv(PROCESSED_DIR / "tdp43_external_position_map.csv")

    if len(base_rows) != 1:
        raise ValueError("Expected exactly one base row for TDP-43")

    residue_rows = init_residue_rows(base_rows[0])
    apply_uniprot_features(residue_rows, feature_rows)
    apply_variant_seed(residue_rows, variant_rows)
    apply_external_map(residue_rows, external_rows)

    output_rows = build_output_rows(residue_rows)
    fieldnames = list(output_rows[0].keys())
    write_csv(OUTPUT_FILE, fieldnames, output_rows)

    print(f"Wrote: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
