from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


PROCESSED_DIR = Path(__file__).resolve().parents[1] / "results/processed"
OUTPUT_FILE = PROCESSED_DIR / "tdp43_mutation_panel.csv"

ONE_TO_THREE = {
    "A": "Ala",
    "R": "Arg",
    "N": "Asn",
    "D": "Asp",
    "C": "Cys",
    "Q": "Gln",
    "E": "Glu",
    "G": "Gly",
    "H": "His",
    "I": "Ile",
    "L": "Leu",
    "K": "Lys",
    "M": "Met",
    "F": "Phe",
    "P": "Pro",
    "S": "Ser",
    "T": "Thr",
    "W": "Trp",
    "Y": "Tyr",
    "V": "Val",
    "*": "Ter",
}

TARGETS = [
    {
        "construct_id": "WT",
        "panel_role": "reference",
        "study_batch": "phase2_core",
        "priority_rank": 1,
        "variant_class": "wildtype",
        "position": "",
        "ref_aa": "",
        "alt_aa": "",
        "variant_notation": "WT",
        "selection_rationale": "Baseline full-length reference for all mutant comparisons.",
    },
    {
        "construct_id": "M337V",
        "panel_role": "primary_mutant",
        "study_batch": "phase2_core",
        "priority_rank": 2,
        "variant_class": "missense",
        "position": "337",
        "ref_aa": "M",
        "alt_aa": "V",
        "variant_notation": "M337V",
        "selection_rationale": "Primary disease mutant for the first WT-vs-mutant PSL study; supported by UniProt, ClinVar, and PhaSePro.",
    },
    {
        "construct_id": "A315T",
        "panel_role": "expansion_mutant",
        "study_batch": "phase2_expansion",
        "priority_rank": 3,
        "variant_class": "missense",
        "position": "315",
        "ref_aa": "A",
        "alt_aa": "T",
        "variant_notation": "A315T",
        "selection_rationale": "ALS-linked C-terminal LCD mutant that extends the core panel into the pathogenic low-complexity region.",
    },
    {
        "construct_id": "Q343R",
        "panel_role": "expansion_mutant",
        "study_batch": "phase2_expansion",
        "priority_rank": 4,
        "variant_class": "missense",
        "position": "343",
        "ref_aa": "Q",
        "alt_aa": "R",
        "variant_notation": "Q343R",
        "selection_rationale": "Pathogenic low-complexity/disordered-region mutant that probes late-LCD maturation effects.",
    },
    {
        "construct_id": "Q331K",
        "panel_role": "expansion_mutant",
        "study_batch": "phase2_expansion",
        "priority_rank": 5,
        "variant_class": "missense",
        "position": "331",
        "ref_aa": "Q",
        "alt_aa": "K",
        "variant_notation": "Q331K",
        "selection_rationale": "Phase-separation-relevant ALS mutant with direct PhaSePro support and pathogenic ClinVar support.",
    },
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def pipe_join(values: list[str] | set[str]) -> str:
    return "|".join(sorted(value for value in values if value))


def three_letter(aa: str) -> str:
    return ONE_TO_THREE.get(aa, aa)


def hgvs_p(ref_aa: str, position: str, alt_aa: str) -> str:
    if not ref_aa or not position or not alt_aa:
        return ""
    return f"p.{three_letter(ref_aa)}{position}{three_letter(alt_aa)}"


def apply_substitution(sequence: str, position: str, ref_aa: str, alt_aa: str) -> str:
    if not position:
        return sequence
    index = int(position) - 1
    if sequence[index] != ref_aa:
        raise ValueError(f"Reference amino acid mismatch at {position}: expected {ref_aa}, found {sequence[index]}")
    return f"{sequence[:index]}{alt_aa}{sequence[index + 1:]}"


def exact_variant_rows(
    external_rows: list[dict[str, str]], database: str, position: str, ref_aa: str, alt_aa: str
) -> list[dict[str, str]]:
    return [
        row
        for row in external_rows
        if row["database"] == database
        and row["record_type"] == "variant"
        and row["position"] == position
        and row["ref_aa"] == ref_aa
        and row["alt_aa"] == alt_aa
    ]


def build_row(
    target: dict[str, str],
    base_row: dict[str, str],
    variant_seed_by_notation: dict[str, dict[str, str]],
    residue_by_position: dict[str, dict[str, str]],
    external_rows: list[dict[str, str]],
) -> dict[str, str]:
    sequence = base_row["sequence"]
    position = target["position"]
    ref_aa = target["ref_aa"]
    alt_aa = target["alt_aa"]

    if target["construct_id"] == "WT":
        return {
            "accession": base_row["accession"],
            "gene_name": base_row["gene_name"],
            "protein_name": base_row["protein_name"],
            "construct_id": target["construct_id"],
            "panel_role": target["panel_role"],
            "study_batch": target["study_batch"],
            "priority_rank": str(target["priority_rank"]),
            "variant_class": target["variant_class"],
            "position": "",
            "ref_aa": "",
            "alt_aa": "",
            "variant_notation": "WT",
            "hgvs_p": "",
            "mutation_count": "0",
            "construct_sequence": sequence,
            "source_support": "UniProt",
            "uniprot_feature_id": "",
            "uniprot_description": "Wild-type full-length TDP-43 reference construct.",
            "uniprot_dbsnp_ids": "",
            "uniprot_pubmed_ids": "",
            "phasepro_ids": "",
            "phasepro_labels": "",
            "phasepro_effect_notes": "",
            "phasepro_pmids": "",
            "clinvar_ids": "",
            "clinvar_labels": "",
            "clinvar_significance": "",
            "clinvar_review_status": "",
            "clinvar_traits": "",
            "site_uniprot_domains": "",
            "site_uniprot_regions": "",
            "site_uniprot_compositional_bias": "",
            "site_phasepro_regions": "",
            "site_disprot_terms": "",
            "site_alphafold_confidence": "",
            "site_alphafold_plddt": "",
            "site_is_disordered": "",
            "site_is_low_complexity": "",
            "site_is_rrm": "",
            "site_pdb_ids": "",
            "selection_rationale": target["selection_rationale"],
        }

    seed_row = variant_seed_by_notation[target["variant_notation"]]
    residue_row = residue_by_position[position]
    phasepro_rows = exact_variant_rows(external_rows, "PhaSePro", position, ref_aa, alt_aa)
    clinvar_rows = exact_variant_rows(external_rows, "ClinVar", position, ref_aa, alt_aa)

    source_support = {"UniProt"}
    if phasepro_rows:
        source_support.add("PhaSePro")
    if clinvar_rows:
        source_support.add("ClinVar")

    return {
        "accession": base_row["accession"],
        "gene_name": base_row["gene_name"],
        "protein_name": base_row["protein_name"],
        "construct_id": target["construct_id"],
        "panel_role": target["panel_role"],
        "study_batch": target["study_batch"],
        "priority_rank": str(target["priority_rank"]),
        "variant_class": target["variant_class"],
        "position": position,
        "ref_aa": ref_aa,
        "alt_aa": alt_aa,
        "variant_notation": target["variant_notation"],
        "hgvs_p": hgvs_p(ref_aa, position, alt_aa),
        "mutation_count": "1",
        "construct_sequence": apply_substitution(sequence, position, ref_aa, alt_aa),
        "source_support": pipe_join(source_support),
        "uniprot_feature_id": seed_row["feature_id"],
        "uniprot_description": seed_row["description"],
        "uniprot_dbsnp_ids": seed_row["dbsnp_ids"],
        "uniprot_pubmed_ids": seed_row["pubmed_ids"],
        "phasepro_ids": pipe_join({row["database_id"] for row in phasepro_rows}),
        "phasepro_labels": pipe_join({row["label"] for row in phasepro_rows}),
        "phasepro_effect_notes": pipe_join({row["note"] for row in phasepro_rows}),
        "phasepro_pmids": pipe_join({row["evidence_id"] for row in phasepro_rows}),
        "clinvar_ids": pipe_join({row["database_id"] for row in clinvar_rows}),
        "clinvar_labels": pipe_join({row["label"] for row in clinvar_rows}),
        "clinvar_significance": pipe_join({row["annotation"] for row in clinvar_rows}),
        "clinvar_review_status": pipe_join({row["evidence_method"] for row in clinvar_rows}),
        "clinvar_traits": pipe_join({row["note"] for row in clinvar_rows}),
        "site_uniprot_domains": residue_row["uniprot_domains"],
        "site_uniprot_regions": residue_row["uniprot_regions"],
        "site_uniprot_compositional_bias": residue_row["uniprot_compositional_bias"],
        "site_phasepro_regions": residue_row["phasepro_regions"],
        "site_disprot_terms": residue_row["disprot_terms"],
        "site_alphafold_confidence": residue_row["alphafold_confidence"],
        "site_alphafold_plddt": residue_row["alphafold_plddt"],
        "site_is_disordered": residue_row["is_disordered"],
        "site_is_low_complexity": residue_row["is_low_complexity"],
        "site_is_rrm": residue_row["is_rrm"],
        "site_pdb_ids": residue_row["pdb_ids"],
        "selection_rationale": target["selection_rationale"],
    }


def main() -> None:
    base_rows = read_csv(PROCESSED_DIR / "tdp43_base.csv")
    variant_rows = read_csv(PROCESSED_DIR / "tdp43_variant_seed.csv")
    residue_rows = read_csv(PROCESSED_DIR / "tdp43_residue_annotation_table.csv")
    external_rows = read_csv(PROCESSED_DIR / "tdp43_external_position_map.csv")

    if len(base_rows) != 1:
        raise ValueError("Expected exactly one base row")

    base_row = base_rows[0]
    variant_seed_by_notation = {row["variant_notation"]: row for row in variant_rows}
    residue_by_position = {row["residue_index"]: row for row in residue_rows}

    output_rows = [
        build_row(target, base_row, variant_seed_by_notation, residue_by_position, external_rows) for target in TARGETS
    ]

    fieldnames = list(output_rows[0].keys())
    write_csv(OUTPUT_FILE, fieldnames, output_rows)
    print(f"Wrote: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
