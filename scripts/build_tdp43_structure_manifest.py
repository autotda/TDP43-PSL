from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


PROCESSED_DIR = Path(__file__).resolve().parents[1] / "results/processed"
RAW_EXTERNAL_DIR = Path(__file__).resolve().parents[1] / "data/raw/external"
OUTPUT_FILE = PROCESSED_DIR / "tdp43_structure_manifest.csv"
PANEL_SITES = {
    315: "A315T",
    331: "Q331K",
    337: "M337V",
    343: "Q343R",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_json(raw_text: str) -> Any:
    return json.loads(raw_text) if raw_text else {}


def pipe_join(values: list[str] | set[str]) -> str:
    return "|".join(sorted(value for value in values if value))


def overlap(start: int, end: int, ref_start: int, ref_end: int) -> bool:
    return not (end < ref_start or start > ref_end)


def region_tags(start: int, end: int) -> list[str]:
    tags: list[str] = []
    if overlap(start, end, 1, 102):
        tags.append("N_terminal")
    if overlap(start, end, 104, 200):
        tags.append("RRM1")
    if overlap(start, end, 191, 262):
        tags.append("RRM2")
    if overlap(start, end, 261, 303):
        tags.append("IDR_261_303")
    if overlap(start, end, 304, 341):
        tags.append("CTD_LCD_core")
    if overlap(start, end, 342, 373):
        tags.append("CTD_low_complexity")
    if overlap(start, end, 374, 414):
        tags.append("C_terminal_tail")
    return tags


def phase4_priority(database: str, start: int, end: int, panel_hits: list[str], full_length: bool) -> str:
    coverage_len = end - start + 1
    if database == "AlphaFoldDB":
        return "tier1"
    if full_length:
        return "tier1"
    if panel_hits and coverage_len >= 30:
        return "tier1"
    if coverage_len >= 60:
        return "tier2"
    return "tier3"


def recommended_use(database: str, tags: list[str], panel_hits: list[str], full_length: bool) -> str:
    if database == "AlphaFoldDB":
        return "full_length_reference_model"
    if full_length:
        return "experimental_full_length_assembly"
    if panel_hits:
        return "phase2_mutant_region_reference"
    if "RRM1" in tags or "RRM2" in tags:
        return "rna_binding_core_reference"
    if "N_terminal" in tags:
        return "ntd_reference"
    return "segmental_reference"


def build_alphafold_row(
    base_row: dict[str, str],
    entry_row: dict[str, str],
    map_rows: list[dict[str, str]],
    prediction_payload: dict[str, Any],
) -> dict[str, str]:
    total_length = int(base_row["length"])
    start = 1
    end = total_length
    tags = region_tags(start, end)
    panel_hits = [name for position, name in PANEL_SITES.items() if start <= position <= end]
    extra = parse_json(entry_row["extra_json"])

    confidence_counts: dict[str, int] = {}
    for row in map_rows:
        label = row["label"]
        confidence_counts[label] = confidence_counts.get(label, 0) + 1

    return {
        "accession": base_row["accession"],
        "gene_name": base_row["gene_name"],
        "protein_name": base_row["protein_name"],
        "database": "AlphaFoldDB",
        "structure_id": entry_row["database_id"],
        "structure_kind": "predicted_model",
        "title": entry_row["display_name"],
        "method": prediction_payload.get("toolUsed", ""),
        "resolution_angstrom": "",
        "chain_ids": "A",
        "uniprot_start": str(start),
        "uniprot_end": str(end),
        "coverage_length": str(total_length),
        "coverage_fraction": f"{total_length / total_length:.3f}",
        "is_full_length": "1",
        "region_tags": pipe_join(tags),
        "panel_sites_covered": pipe_join(panel_hits),
        "phase4_priority": phase4_priority("AlphaFoldDB", start, end, panel_hits, True),
        "recommended_use": recommended_use("AlphaFoldDB", tags, panel_hits, True),
        "source_url": entry_row["source_url"],
        "download_cif_url": extra.get("cifUrl", ""),
        "download_pdb_url": extra.get("pdbUrl", ""),
        "download_aux_url": extra.get("paeDocUrl", ""),
        "citation_pmid": "",
        "citation_doi": "",
        "quality_summary": f"global_plddt={prediction_payload.get('globalMetricValue', '')}",
        "confidence_profile": pipe_join(
            {f"{key}:{value}" for key, value in sorted(confidence_counts.items())}
        ),
        "local_metadata_path": "data/raw/external/alphafold_Q13148_prediction.json",
        "notes": (
            f"model_created={prediction_payload.get('modelCreatedDate', '')}; "
            f"very_low={prediction_payload.get('fractionPlddtVeryLow', '')}; "
            f"low={prediction_payload.get('fractionPlddtLow', '')}; "
            f"confident={prediction_payload.get('fractionPlddtConfident', '')}; "
            f"very_high={prediction_payload.get('fractionPlddtVeryHigh', '')}"
        ),
    }


def build_pdb_rows(
    base_row: dict[str, str],
    entry_rows: list[dict[str, str]],
    map_rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    total_length = int(base_row["length"])
    map_by_id = {row["database_id"]: row for row in map_rows}
    rows: list[dict[str, str]] = []

    for entry_row in entry_rows:
        structure_id = entry_row["database_id"]
        span_row = map_by_id.get(structure_id)
        if not span_row:
            continue

        start = int(span_row["start"])
        end = int(span_row["end"])
        coverage_length = end - start + 1
        full_length = start == 1 and end == total_length
        tags = region_tags(start, end)
        panel_hits = [name for position, name in PANEL_SITES.items() if start <= position <= end]
        extra = parse_json(entry_row["extra_json"])
        xref_props = extra.get("uniprot_xref_properties", {})

        rows.append(
            {
                "accession": base_row["accession"],
                "gene_name": base_row["gene_name"],
                "protein_name": base_row["protein_name"],
                "database": "PDB",
                "structure_id": structure_id,
                "structure_kind": "experimental_structure",
                "title": entry_row["display_name"],
                "method": entry_row["evidence_method"],
                "resolution_angstrom": xref_props.get("Resolution", ""),
                "chain_ids": span_row["chain_ids"],
                "uniprot_start": str(start),
                "uniprot_end": str(end),
                "coverage_length": str(coverage_length),
                "coverage_fraction": f"{coverage_length / total_length:.3f}",
                "is_full_length": "1" if full_length else "0",
                "region_tags": pipe_join(tags),
                "panel_sites_covered": pipe_join(panel_hits),
                "phase4_priority": phase4_priority("PDB", start, end, panel_hits, full_length),
                "recommended_use": recommended_use("PDB", tags, panel_hits, full_length),
                "source_url": entry_row["source_url"],
                "download_cif_url": f"https://files.rcsb.org/download/{structure_id}.cif",
                "download_pdb_url": f"https://files.rcsb.org/download/{structure_id}.pdb",
                "download_aux_url": "",
                "citation_pmid": str(extra.get("citation_pmid", "")),
                "citation_doi": extra.get("citation_doi", ""),
                "quality_summary": f"method={entry_row['evidence_method']}; resolution={xref_props.get('Resolution', '')}",
                "confidence_profile": "",
                "local_metadata_path": "data/raw/external/pdb_Q13148_entries.json",
                "notes": span_row["note"],
            }
        )

    return rows


def main() -> None:
    base_row = read_csv(PROCESSED_DIR / "tdp43_base.csv")[0]
    entry_rows = read_csv(PROCESSED_DIR / "tdp43_external_entries.csv")
    map_rows = read_csv(PROCESSED_DIR / "tdp43_external_position_map.csv")
    prediction_payload = json.loads((RAW_EXTERNAL_DIR / "alphafold_Q13148_prediction.json").read_text(encoding="utf-8"))

    alphafold_entry = next(row for row in entry_rows if row["database"] == "AlphaFoldDB")
    alphafold_map_rows = [row for row in map_rows if row["database"] == "AlphaFoldDB"]
    pdb_entry_rows = [row for row in entry_rows if row["database"] == "PDB"]
    pdb_map_rows = [row for row in map_rows if row["database"] == "PDB" and row["record_type"] == "chain_span"]

    manifest_rows = [build_alphafold_row(base_row, alphafold_entry, alphafold_map_rows, prediction_payload)]
    manifest_rows.extend(build_pdb_rows(base_row, pdb_entry_rows, pdb_map_rows))

    manifest_rows.sort(
        key=lambda row: (
            row["phase4_priority"],
            row["database"],
            int(row["uniprot_start"]),
            int(row["uniprot_end"]),
            row["structure_id"],
        )
    )

    fieldnames = list(manifest_rows[0].keys())
    write_csv(OUTPUT_FILE, fieldnames, manifest_rows)
    print(f"Wrote: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
