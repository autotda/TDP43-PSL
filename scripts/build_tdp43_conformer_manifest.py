from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


PROCESSED_DIR = Path(__file__).resolve().parents[1] / "results/processed"
OUTPUT_FILE = PROCESSED_DIR / "tdp43_conformer_manifest.csv"
CTD_START = 267
CTD_END = 414
RRM_START = 96
RRM_END = 269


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


def region_sequence(sequence: str, start: int, end: int) -> str:
    return sequence[start - 1 : end]


def priority_from_panel_role(panel_role: str) -> str:
    if panel_role in {"reference", "primary_mutant"}:
        return "tier1"
    return "tier2"


def full_length_structures(structure_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [row for row in structure_rows if row["is_full_length"] == "1" and row["database"] == "PDB"]


def pathology_structures(structure_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    keywords = ("amyloid", "fibril", "filament", "pathological")
    out = []
    for row in structure_rows:
        title = row["title"].lower()
        if row["database"] != "PDB":
            continue
        if row["method"] == "EM" or any(keyword in title for keyword in keywords):
            out.append(row)
    return out


def rrm_structures(structure_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [row for row in structure_rows if row["recommended_use"] == "rna_binding_core_reference"]


def ctd_structures(structure_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    out = []
    for row in structure_rows:
        if row["database"] != "PDB":
            continue
        if int(row["uniprot_end"]) < CTD_START or int(row["uniprot_start"]) > CTD_END:
            continue
        if row["panel_sites_covered"]:
            out.append(row)
    return out


def ctd_em_structures(structure_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [row for row in ctd_structures(structure_rows) if row["method"] == "EM"]


def row_template(
    base_row: dict[str, str],
    construct_row: dict[str, str],
    conformer_id: str,
    region_start: int,
    region_end: int,
    region_label: str,
    ensemble_role: str,
    sampling_level: str,
    recommended_method: str,
    recommended_forcefield: str,
    oligomeric_state: str,
    target_state: str,
    seed_structure_ids: str,
    reference_structure_ids: str,
    pathology_reference_ids: str,
    priority: str,
    status: str,
    output_stub: str,
    notes: str,
) -> dict[str, str]:
    full_sequence = construct_row["construct_sequence"]
    variant_notation = construct_row["variant_notation"]
    mutation_application = "none" if variant_notation == "WT" else "in_silico_substitution"
    panel_site = variant_notation if variant_notation != "WT" else ""
    return {
        "accession": base_row["accession"],
        "gene_name": base_row["gene_name"],
        "protein_name": base_row["protein_name"],
        "construct_id": construct_row["construct_id"],
        "panel_role": construct_row["panel_role"],
        "study_batch": construct_row["study_batch"],
        "conformer_id": conformer_id,
        "region_start": str(region_start),
        "region_end": str(region_end),
        "region_label": region_label,
        "region_sequence": region_sequence(full_sequence, region_start, region_end),
        "panel_site": panel_site,
        "panel_site_context": construct_row["variant_notation"] if construct_row["variant_notation"] != "WT" else construct_row.get("phasepro_labels", ""),
        "ensemble_role": ensemble_role,
        "sampling_level": sampling_level,
        "recommended_method": recommended_method,
        "recommended_forcefield": recommended_forcefield,
        "oligomeric_state": oligomeric_state,
        "target_state": target_state,
        "mutation_application": mutation_application,
        "seed_structure_ids": seed_structure_ids,
        "reference_structure_ids": reference_structure_ids,
        "pathology_reference_ids": pathology_reference_ids,
        "priority": priority,
        "status": status,
        "output_stub": output_stub,
        "notes": notes,
    }


def build_reference_rows(
    base_row: dict[str, str],
    wt_row: dict[str, str],
    af_row: dict[str, str],
    structure_rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    full_length_ids = pipe_join(row["structure_id"] for row in full_length_structures(structure_rows))
    pathology_ids = pipe_join(row["structure_id"] for row in pathology_structures(structure_rows))
    rrm_ids = pipe_join(row["structure_id"] for row in rrm_structures(structure_rows))
    ctd_ids = pipe_join(row["structure_id"] for row in ctd_structures(structure_rows))
    ctd_em_ids = pipe_join(row["structure_id"] for row in ctd_em_structures(structure_rows))

    return [
        row_template(
            base_row=base_row,
            construct_row=wt_row,
            conformer_id="WT_full_length_monomer_seed",
            region_start=1,
            region_end=int(base_row["length"]),
            region_label="full_length_1_414",
            ensemble_role="reference_monomer_seed",
            sampling_level="single_chain_atomistic",
            recommended_method="AlphaFold seed + IDR-aware restrained relaxation before downstream sampling",
            recommended_forcefield="CHARMM36m or a99SB-disp",
            oligomeric_state="monomer",
            target_state="baseline_monomer",
            seed_structure_ids=af_row["structure_id"],
            reference_structure_ids=full_length_ids,
            pathology_reference_ids=pathology_ids,
            priority="tier1",
            status="ready_for_setup",
            output_stub="conformers/WT/full_length_monomer_seed",
            notes="Use as the default WT monomeric seed; do not interpret low-confidence IDR coordinates as converged structure.",
        ),
        row_template(
            base_row=base_row,
            construct_row=wt_row,
            conformer_id="WT_full_length_pathology_reference",
            region_start=1,
            region_end=int(base_row["length"]),
            region_label="full_length_1_414",
            ensemble_role="mature_state_reference",
            sampling_level="static_reference",
            recommended_method="Use cryo-EM pathological assemblies as terminal-state references for liquid-to-solid comparisons",
            recommended_forcefield="none",
            oligomeric_state="fibrillar_assembly",
            target_state="pathological_solid_reference",
            seed_structure_ids=pathology_ids,
            reference_structure_ids=full_length_ids,
            pathology_reference_ids=pathology_ids,
            priority="tier1",
            status="ready_reference",
            output_stub="conformers/references/full_length_pathology",
            notes="These are comparison references for mature/solid states, not starting monomeric conformers.",
        ),
        row_template(
            base_row=base_row,
            construct_row=wt_row,
            conformer_id="WT_RRM_core_experimental_ensemble",
            region_start=RRM_START,
            region_end=RRM_END,
            region_label="RRM_core_96_269",
            ensemble_role="domain_reference_ensemble",
            sampling_level="single_chain_atomistic",
            recommended_method="Import experimental RRM structures as a local reference ensemble for RNA-binding-core restraints and validation",
            recommended_forcefield="experimental_reference",
            oligomeric_state="monomer",
            target_state="RNA_binding_core_reference",
            seed_structure_ids=rrm_ids,
            reference_structure_ids=rrm_ids,
            pathology_reference_ids="",
            priority="tier2",
            status="ready_reference",
            output_stub="conformers/references/rrm_core",
            notes="Use for domain-level checks and for separating folded-core signals from CTD-driven LLPS effects.",
        ),
        row_template(
            base_row=base_row,
            construct_row=wt_row,
            conformer_id="WT_CTD_LCD_atomistic_ensemble",
            region_start=CTD_START,
            region_end=CTD_END,
            region_label="CTD_LCD_267_414",
            ensemble_role="segment_atomistic_ensemble",
            sampling_level="single_chain_atomistic",
            recommended_method="Enhanced-sampling atomistic ensemble for the CTD/LCD segment using segmental PDB templates and sequence-based remodeling",
            recommended_forcefield="CHARMM36m or a99SB-disp",
            oligomeric_state="monomer",
            target_state="precondensate_disordered_ensemble",
            seed_structure_ids=ctd_ids,
            reference_structure_ids=ctd_ids,
            pathology_reference_ids=ctd_em_ids,
            priority="tier1",
            status="planned",
            output_stub="conformers/WT/ctd_lcd_atomistic",
            notes="This is the main WT segment ensemble for mutation comparisons in the phase-separation-driving region.",
        ),
        row_template(
            base_row=base_row,
            construct_row=wt_row,
            conformer_id="WT_CTD_LCD_multichain_CG",
            region_start=CTD_START,
            region_end=CTD_END,
            region_label="CTD_LCD_267_414",
            ensemble_role="condensate_sampling",
            sampling_level="multichain_coarse_grained",
            recommended_method="Multichain LLPS sampling on the CTD/LCD segment to probe liquid, demixed, and gel-like regimes",
            recommended_forcefield="CALVADOS2, Mpipi, or Martini3-IDP",
            oligomeric_state="multichain_condensate",
            target_state="liquid_to_gel_transition",
            seed_structure_ids=af_row["structure_id"],
            reference_structure_ids=ctd_ids,
            pathology_reference_ids=pipe_join(set(pathology_ids.split("|")) | set(ctd_em_ids.split("|"))),
            priority="tier1",
            status="planned",
            output_stub="conformers/WT/ctd_lcd_multichain_cg",
            notes="Use this row for the baseline LLPS trajectory family before introducing disease mutations.",
        ),
    ]


def build_mutant_rows(
    base_row: dict[str, str],
    construct_rows: list[dict[str, str]],
    af_row: dict[str, str],
    structure_rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    ctd_ids = pipe_join(row["structure_id"] for row in ctd_structures(structure_rows))
    ctd_em_ids = pipe_join(row["structure_id"] for row in ctd_em_structures(structure_rows))
    pathology_ids = pipe_join(row["structure_id"] for row in pathology_structures(structure_rows))
    full_length_ids = pipe_join(row["structure_id"] for row in full_length_structures(structure_rows))

    out: list[dict[str, str]] = []
    for construct_row in construct_rows:
        if construct_row["construct_id"] == "WT":
            continue

        construct_id = construct_row["construct_id"]
        priority = priority_from_panel_role(construct_row["panel_role"])

        out.append(
            row_template(
                base_row=base_row,
                construct_row=construct_row,
                conformer_id=f"{construct_id}_full_length_monomer_seed",
                region_start=1,
                region_end=int(base_row["length"]),
                region_label="full_length_1_414",
                ensemble_role="mutant_monomer_seed",
                sampling_level="single_chain_atomistic",
                recommended_method="Apply in-silico substitution onto the AlphaFold full-length seed, then relax locally before graph extraction",
                recommended_forcefield="CHARMM36m or a99SB-disp",
                oligomeric_state="monomer",
                target_state="mutant_monomer_seed",
                seed_structure_ids=af_row["structure_id"],
                reference_structure_ids=full_length_ids,
                pathology_reference_ids=pathology_ids,
                priority=priority,
                status="planned",
                output_stub=f"conformers/{construct_id}/full_length_monomer_seed",
                notes="Use for whole-protein node features and mutation-aware graph construction; compare against WT monomer and mature-state references.",
            )
        )
        out.append(
            row_template(
                base_row=base_row,
                construct_row=construct_row,
                conformer_id=f"{construct_id}_CTD_LCD_atomistic_ensemble",
                region_start=CTD_START,
                region_end=CTD_END,
                region_label="CTD_LCD_267_414",
                ensemble_role="mutant_segment_atomistic_ensemble",
                sampling_level="single_chain_atomistic",
                recommended_method="Mutate the CTD/LCD segment in silico and sample a disorder-aware atomistic ensemble anchored by available CTD segment structures",
                recommended_forcefield="CHARMM36m or a99SB-disp",
                oligomeric_state="monomer",
                target_state="mutant_precondensate_ensemble",
                seed_structure_ids=ctd_ids,
                reference_structure_ids=ctd_ids,
                pathology_reference_ids=ctd_em_ids,
                priority=priority,
                status="planned",
                output_stub=f"conformers/{construct_id}/ctd_lcd_atomistic",
                notes="Primary segment-level ensemble for mutation effect analysis before running PSL over maturation trajectories.",
            )
        )
        out.append(
            row_template(
                base_row=base_row,
                construct_row=construct_row,
                conformer_id=f"{construct_id}_CTD_LCD_multichain_CG",
                region_start=CTD_START,
                region_end=CTD_END,
                region_label="CTD_LCD_267_414",
                ensemble_role="mutant_condensate_sampling",
                sampling_level="multichain_coarse_grained",
                recommended_method="Run multichain CG LLPS simulations for the mutant CTD/LCD segment to compare liquid, demixed, and aged states against WT",
                recommended_forcefield="CALVADOS2, Mpipi, or Martini3-IDP",
                oligomeric_state="multichain_condensate",
                target_state="mutation_driven_maturation_shift",
                seed_structure_ids=af_row["structure_id"],
                reference_structure_ids=ctd_ids,
                pathology_reference_ids=pipe_join(set(pathology_ids.split("|")) | set(ctd_em_ids.split("|"))),
                priority=priority,
                status="planned",
                output_stub=f"conformers/{construct_id}/ctd_lcd_multichain_cg",
                notes="This is the main LLPS trajectory family for detecting early topology shifts relative to WT.",
            )
        )

    return out


def main() -> None:
    base_row = read_csv(PROCESSED_DIR / "tdp43_base.csv")[0]
    mutation_rows = read_csv(PROCESSED_DIR / "tdp43_mutation_panel.csv")
    structure_rows = read_csv(PROCESSED_DIR / "tdp43_structure_manifest.csv")

    af_row = next(row for row in structure_rows if row["database"] == "AlphaFoldDB")
    wt_row = next(row for row in mutation_rows if row["construct_id"] == "WT")

    output_rows = []
    output_rows.extend(build_reference_rows(base_row, wt_row, af_row, structure_rows))
    output_rows.extend(build_mutant_rows(base_row, mutation_rows, af_row, structure_rows))

    output_rows.sort(
        key=lambda row: (
            row["priority"],
            row["construct_id"],
            row["sampling_level"],
            int(row["region_start"]),
            row["conformer_id"],
        )
    )

    fieldnames = list(output_rows[0].keys())
    write_csv(OUTPUT_FILE, fieldnames, output_rows)
    print(f"Wrote: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
