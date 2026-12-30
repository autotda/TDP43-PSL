from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


PROCESSED_DIR = Path(__file__).resolve().parents[1] / "results/processed"
OUTPUT_FILE = PROCESSED_DIR / "tdp43_model_ready_nodes.csv"

AA_PROPERTIES = {
    "A": {"group": "hydrophobic", "charge_class": "neutral", "charge_sign": 0, "hydropathy": 1.8, "aromatic": 0, "polar": 0, "hydrophobic": 1, "positive": 0, "negative": 0, "gly": 0, "pro": 0, "special": 0},
    "R": {"group": "basic", "charge_class": "positive", "charge_sign": 1, "hydropathy": -4.5, "aromatic": 0, "polar": 1, "hydrophobic": 0, "positive": 1, "negative": 0, "gly": 0, "pro": 0, "special": 0},
    "N": {"group": "polar", "charge_class": "neutral", "charge_sign": 0, "hydropathy": -3.5, "aromatic": 0, "polar": 1, "hydrophobic": 0, "positive": 0, "negative": 0, "gly": 0, "pro": 0, "special": 0},
    "D": {"group": "acidic", "charge_class": "negative", "charge_sign": -1, "hydropathy": -3.5, "aromatic": 0, "polar": 1, "hydrophobic": 0, "positive": 0, "negative": 1, "gly": 0, "pro": 0, "special": 0},
    "C": {"group": "special", "charge_class": "neutral", "charge_sign": 0, "hydropathy": 2.5, "aromatic": 0, "polar": 1, "hydrophobic": 1, "positive": 0, "negative": 0, "gly": 0, "pro": 0, "special": 1},
    "Q": {"group": "polar", "charge_class": "neutral", "charge_sign": 0, "hydropathy": -3.5, "aromatic": 0, "polar": 1, "hydrophobic": 0, "positive": 0, "negative": 0, "gly": 0, "pro": 0, "special": 0},
    "E": {"group": "acidic", "charge_class": "negative", "charge_sign": -1, "hydropathy": -3.5, "aromatic": 0, "polar": 1, "hydrophobic": 0, "positive": 0, "negative": 1, "gly": 0, "pro": 0, "special": 0},
    "G": {"group": "special", "charge_class": "neutral", "charge_sign": 0, "hydropathy": -0.4, "aromatic": 0, "polar": 0, "hydrophobic": 0, "positive": 0, "negative": 0, "gly": 1, "pro": 0, "special": 1},
    "H": {"group": "basic", "charge_class": "positive_weak", "charge_sign": 1, "hydropathy": -3.2, "aromatic": 1, "polar": 1, "hydrophobic": 0, "positive": 1, "negative": 0, "gly": 0, "pro": 0, "special": 0},
    "I": {"group": "hydrophobic", "charge_class": "neutral", "charge_sign": 0, "hydropathy": 4.5, "aromatic": 0, "polar": 0, "hydrophobic": 1, "positive": 0, "negative": 0, "gly": 0, "pro": 0, "special": 0},
    "L": {"group": "hydrophobic", "charge_class": "neutral", "charge_sign": 0, "hydropathy": 3.8, "aromatic": 0, "polar": 0, "hydrophobic": 1, "positive": 0, "negative": 0, "gly": 0, "pro": 0, "special": 0},
    "K": {"group": "basic", "charge_class": "positive", "charge_sign": 1, "hydropathy": -3.9, "aromatic": 0, "polar": 1, "hydrophobic": 0, "positive": 1, "negative": 0, "gly": 0, "pro": 0, "special": 0},
    "M": {"group": "hydrophobic", "charge_class": "neutral", "charge_sign": 0, "hydropathy": 1.9, "aromatic": 0, "polar": 0, "hydrophobic": 1, "positive": 0, "negative": 0, "gly": 0, "pro": 0, "special": 0},
    "F": {"group": "aromatic", "charge_class": "neutral", "charge_sign": 0, "hydropathy": 2.8, "aromatic": 1, "polar": 0, "hydrophobic": 1, "positive": 0, "negative": 0, "gly": 0, "pro": 0, "special": 0},
    "P": {"group": "special", "charge_class": "neutral", "charge_sign": 0, "hydropathy": -1.6, "aromatic": 0, "polar": 0, "hydrophobic": 1, "positive": 0, "negative": 0, "gly": 0, "pro": 1, "special": 1},
    "S": {"group": "polar", "charge_class": "neutral", "charge_sign": 0, "hydropathy": -0.8, "aromatic": 0, "polar": 1, "hydrophobic": 0, "positive": 0, "negative": 0, "gly": 0, "pro": 0, "special": 0},
    "T": {"group": "polar", "charge_class": "neutral", "charge_sign": 0, "hydropathy": -0.7, "aromatic": 0, "polar": 1, "hydrophobic": 0, "positive": 0, "negative": 0, "gly": 0, "pro": 0, "special": 0},
    "W": {"group": "aromatic", "charge_class": "neutral", "charge_sign": 0, "hydropathy": -0.9, "aromatic": 1, "polar": 0, "hydrophobic": 1, "positive": 0, "negative": 0, "gly": 0, "pro": 0, "special": 0},
    "Y": {"group": "aromatic", "charge_class": "neutral", "charge_sign": 0, "hydropathy": -1.3, "aromatic": 1, "polar": 1, "hydrophobic": 0, "positive": 0, "negative": 0, "gly": 0, "pro": 0, "special": 0},
    "V": {"group": "hydrophobic", "charge_class": "neutral", "charge_sign": 0, "hydropathy": 4.2, "aromatic": 0, "polar": 0, "hydrophobic": 1, "positive": 0, "negative": 0, "gly": 0, "pro": 0, "special": 0},
}
PANEL_POSITIONS = {315, 331, 337, 343}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def has_token(text: str, token: str) -> bool:
    return token.lower() in (text or "").lower()


def flag(value: bool) -> str:
    return "1" if value else "0"


def parse_float(text: str) -> float:
    return float(text) if text else 0.0


def build_rows(
    residue_rows: list[dict[str, str]],
    mutation_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []

    for construct in mutation_rows:
        construct_sequence = construct["construct_sequence"]
        mutation_position = int(construct["position"]) if construct["position"] else None

        for residue in residue_rows:
            position = int(residue["residue_index"])
            wt_aa = residue["residue_aa"]
            construct_aa = construct_sequence[position - 1]
            props = AA_PROPERTIES[construct_aa]

            is_mutated_site = mutation_position == position
            is_panel_site = position in PANEL_POSITIONS
            is_nls = has_token(residue["uniprot_motifs"], "Nuclear localization signal")
            is_nes = has_token(residue["uniprot_motifs"], "Nuclear export signal")
            is_ubqln2_region = has_token(residue["uniprot_regions"], "Interaction with UBQLN2")
            is_phasepro_region = bool(residue["phasepro_regions"])
            is_prion_like = has_token(residue["phasepro_regions"], "prion-like")
            is_ctd_lcd = position >= 267
            is_disprot_condensate = has_token(residue["disprot_terms"], "molecular condensate scaffold activity") or has_token(residue["disprot_terms"], "intracellular non-membrane-bounded organelle")
            is_amyloid_term = has_token(residue["disprot_terms"], "amyloid fibril formation") or has_token(residue["disprot_terms"], "disorder to order")
            is_ptm_site = bool(residue["uniprot_ptms"])
            is_pathogenic_site = (
                has_token(residue["clinvar_significance"], "Pathogenic")
                or residue["has_uniprot_variant"] == "1"
                or residue["has_phasepro_variant"] == "1"
            )
            is_rna_binding_prior = residue["is_rrm"] == "1"

            alphafold_plddt = parse_float(residue["alphafold_plddt"])
            sheaf_charge = float(props["charge_sign"])
            sheaf_hydropathy = float(props["hydropathy"])
            sheaf_rna_binding_prior = 1.0 if is_rna_binding_prior else 0.0
            sheaf_disorder_prior = 1.0 if residue["is_disordered"] == "1" else 0.0
            sheaf_low_complexity_prior = 1.0 if residue["is_low_complexity"] == "1" else 0.0
            sheaf_llps_prior = 1.0 if (is_phasepro_region or is_disprot_condensate or is_amyloid_term or is_ctd_lcd) else 0.0
            sheaf_ptm_prior = 1.0 if is_ptm_site else 0.0
            sheaf_pathogenic_prior = 1.0 if is_pathogenic_site else 0.0
            sheaf_mutation_prior = 1.0 if is_mutated_site else 0.0
            sheaf_structure_confidence = alphafold_plddt / 100.0 if alphafold_plddt else 0.0

            output_rows.append(
                {
                    "accession": residue["accession"],
                    "gene_name": residue["gene_name"],
                    "protein_name": residue["protein_name"],
                    "construct_id": construct["construct_id"],
                    "panel_role": construct["panel_role"],
                    "study_batch": construct["study_batch"],
                    "variant_notation": construct["variant_notation"],
                    "node_id": f"{construct['construct_id']}:{position}",
                    "residue_index": residue["residue_index"],
                    "wt_residue_aa": wt_aa,
                    "node_residue_aa": construct_aa,
                    "mutation_ref_aa": construct["ref_aa"] if is_mutated_site else "",
                    "mutation_alt_aa": construct["alt_aa"] if is_mutated_site else "",
                    "is_mutated_site": flag(is_mutated_site),
                    "is_panel_site": flag(is_panel_site),
                    "aa_group": props["group"],
                    "aa_charge_class": props["charge_class"],
                    "aa_charge_sign": str(props["charge_sign"]),
                    "aa_hydropathy_kd": f"{float(props['hydropathy']):.2f}",
                    "aa_is_aromatic": str(props["aromatic"]),
                    "aa_is_polar": str(props["polar"]),
                    "aa_is_hydrophobic": str(props["hydrophobic"]),
                    "aa_is_positive": str(props["positive"]),
                    "aa_is_negative": str(props["negative"]),
                    "aa_is_gly": str(props["gly"]),
                    "aa_is_pro": str(props["pro"]),
                    "aa_is_special": str(props["special"]),
                    "source_databases": residue["source_databases"],
                    "database_support_count": residue["database_support_count"],
                    "uniprot_domains": residue["uniprot_domains"],
                    "uniprot_regions": residue["uniprot_regions"],
                    "uniprot_motifs": residue["uniprot_motifs"],
                    "uniprot_ptms": residue["uniprot_ptms"],
                    "phasepro_regions": residue["phasepro_regions"],
                    "disprot_terms": residue["disprot_terms"],
                    "clinvar_significance": residue["clinvar_significance"],
                    "alphafold_plddt": residue["alphafold_plddt"],
                    "alphafold_confidence": residue["alphafold_confidence"],
                    "pdb_span_count": residue["pdb_span_count"],
                    "is_rrm": residue["is_rrm"],
                    "is_nls": flag(is_nls),
                    "is_nes": flag(is_nes),
                    "is_ubqln2_region": flag(is_ubqln2_region),
                    "is_ctd_lcd": flag(is_ctd_lcd),
                    "is_phasepro_region": flag(is_phasepro_region),
                    "is_prion_like_region": flag(is_prion_like),
                    "is_disprot_condensate": flag(is_disprot_condensate),
                    "is_amyloid_term": flag(is_amyloid_term),
                    "is_disordered": residue["is_disordered"],
                    "is_low_complexity": residue["is_low_complexity"],
                    "is_ptm_site": flag(is_ptm_site),
                    "is_pathogenic_site": flag(is_pathogenic_site),
                    "is_pdb_covered": residue["is_pdb_covered"],
                    "sheaf_charge": f"{sheaf_charge:.2f}",
                    "sheaf_hydropathy": f"{sheaf_hydropathy:.2f}",
                    "sheaf_rna_binding_prior": f"{sheaf_rna_binding_prior:.2f}",
                    "sheaf_disorder_prior": f"{sheaf_disorder_prior:.2f}",
                    "sheaf_low_complexity_prior": f"{sheaf_low_complexity_prior:.2f}",
                    "sheaf_llps_prior": f"{sheaf_llps_prior:.2f}",
                    "sheaf_ptm_prior": f"{sheaf_ptm_prior:.2f}",
                    "sheaf_pathogenic_prior": f"{sheaf_pathogenic_prior:.2f}",
                    "sheaf_mutation_prior": f"{sheaf_mutation_prior:.2f}",
                    "sheaf_structure_confidence": f"{sheaf_structure_confidence:.2f}",
                }
            )

    return output_rows


def main() -> None:
    residue_rows = read_csv(PROCESSED_DIR / "tdp43_residue_annotation_table.csv")
    mutation_rows = read_csv(PROCESSED_DIR / "tdp43_mutation_panel.csv")

    output_rows = build_rows(residue_rows, mutation_rows)
    fieldnames = list(output_rows[0].keys())
    write_csv(OUTPUT_FILE, fieldnames, output_rows)
    print(f"Wrote: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
