from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any


ACCESSION = "Q13148"
RAW_FILENAMES = ["Q13148.json", "Q13148.fasta", "Q13148.tsv"]
FEATURE_GROUPS = {
    "Chain": "chain",
    "Region": "region",
    "Domain": "domain",
    "Motif": "motif",
    "Compositional bias": "compositional_bias",
    "Modified residue": "ptm",
    "Natural variant": "natural_variant",
    "Binding site": "binding_functional_site",
    "Site": "binding_functional_site",
    "Active site": "binding_functional_site",
    "Metal binding": "binding_functional_site",
    "DNA binding": "binding_functional_site",
    "Nucleotide binding": "binding_functional_site",
}
LINKED_NAME_KEYS = [
    "Description",
    "EntryName",
    "ProteinId",
    "GeneId",
    "GeneID",
    "MoleculeType",
]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def ensure_raw_inputs(root: Path) -> Path:
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for filename in RAW_FILENAMES:
        source_path = root / filename
        target_path = raw_dir / filename
        if not target_path.exists() and source_path.exists():
            shutil.copy2(source_path, target_path)

    json_path = raw_dir / f"{ACCESSION}.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Missing UniProt JSON file: {json_path}")

    return json_path


def processed_dir(root: Path) -> Path:
    output_dir = root / "results" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def load_uniprot_json(json_path: Path) -> dict[str, Any]:
    return json.loads(json_path.read_text(encoding="utf-8"))


def get_gene_name(data: dict[str, Any]) -> str:
    for gene in data.get("genes", []):
        gene_name = (gene.get("geneName") or {}).get("value")
        if gene_name:
            return gene_name
    return ""


def get_protein_name(data: dict[str, Any]) -> str:
    description = data.get("proteinDescription") or {}
    recommended = ((description.get("recommendedName") or {}).get("fullName") or {}).get("value")
    if recommended:
        return recommended

    submission_names = description.get("submissionNames") or []
    for item in submission_names:
        value = ((item.get("fullName") or {}).get("value"))
        if value:
            return value

    return ""


def normalize_reviewed_status(entry_type: str) -> str:
    lowered = entry_type.lower()
    if "reviewed" in lowered:
        return "reviewed"
    if "unreviewed" in lowered:
        return "unreviewed"
    return ""


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def location_value(location: dict[str, Any], edge: str, key: str) -> str:
    edge_data = location.get(edge) or {}
    value = edge_data.get(key)
    return "" if value is None else str(value)


def sequence_slice(sequence: str, start: str, end: str) -> str:
    if not sequence or not start or not end:
        return ""
    start_int = int(start)
    end_int = int(end)
    if start_int < 1 or end_int > len(sequence):
        return ""
    return sequence[start_int - 1 : end_int]


def alt_sequence_text(alternative_sequence: Any) -> tuple[str, str]:
    if not isinstance(alternative_sequence, dict):
        return "", ""

    original = alternative_sequence.get("originalSequence") or ""
    alternatives = alternative_sequence.get("alternativeSequences") or []
    return original, "|".join(alternatives)


def evidence_text(evidences: list[dict[str, Any]]) -> tuple[str, str]:
    pubmed_ids = []
    for evidence in evidences:
        if evidence.get("source") == "PubMed" and evidence.get("id"):
            pubmed_ids.append(str(evidence["id"]))
    return "|".join(pubmed_ids), compact_json(evidences)


def feature_xref_text(feature_xrefs: list[dict[str, Any]]) -> tuple[str, str]:
    ids = []
    for item in feature_xrefs:
        database = item.get("database") or ""
        item_id = item.get("id") or ""
        if database or item_id:
            ids.append(f"{database}:{item_id}".rstrip(":"))
    return "|".join(ids), compact_json(feature_xrefs)


def should_include_feature(feature: dict[str, Any]) -> bool:
    feature_type = feature.get("type", "")
    if feature_type in FEATURE_GROUPS:
        return True
    return bool(feature.get("featureCrossReferences"))


def feature_group(feature: dict[str, Any]) -> str:
    feature_type = feature.get("type", "")
    if feature_type in FEATURE_GROUPS:
        return FEATURE_GROUPS[feature_type]
    if feature.get("featureCrossReferences"):
        return "cross_reference_related"
    return "other"


def choose_linked_name(xref: dict[str, Any]) -> str:
    properties = xref.get("properties") or []
    for key in LINKED_NAME_KEYS:
        for prop in properties:
            if prop.get("key") == key and prop.get("value") and prop.get("value") != "-":
                return str(prop["value"])
    return ""


def build_note(xref: dict[str, Any]) -> str:
    chunks = []
    for prop in xref.get("properties") or []:
        key = prop.get("key") or ""
        value = prop.get("value") or ""
        if key and value and value != "-":
            chunks.append(f"{key}={value}")
    return "; ".join(chunks)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_base_row(data: dict[str, Any]) -> dict[str, Any]:
    sequence = data.get("sequence") or {}
    xrefs = data.get("uniProtKBCrossReferences") or []
    databases = sorted({xref.get("database", "") for xref in xrefs if xref.get("database")})

    return {
        "accession": data.get("primaryAccession", ""),
        "entry_name": data.get("uniProtkbId", ""),
        "gene_name": get_gene_name(data),
        "protein_name": get_protein_name(data),
        "organism": (data.get("organism") or {}).get("scientificName", ""),
        "taxon_id": (data.get("organism") or {}).get("taxonId", ""),
        "length": sequence.get("length", ""),
        "sequence": sequence.get("value", ""),
        "reviewed_status": normalize_reviewed_status(data.get("entryType", "")),
        "entry_type": data.get("entryType", ""),
        "cross_reference_count": len(xrefs),
        "cross_reference_databases": "|".join(databases),
        "cross_references_json": compact_json(xrefs),
    }


def build_feature_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    sequence = (data.get("sequence") or {}).get("value", "")
    accession = data.get("primaryAccession", "")

    for feature in data.get("features") or []:
        if not should_include_feature(feature):
            continue

        location = feature.get("location") or {}
        start = location_value(location, "start", "value")
        end = location_value(location, "end", "value")
        original_sequence, alternative_sequence = alt_sequence_text(feature.get("alternativeSequence"))
        evidences = feature.get("evidences") or []
        feature_xrefs = feature.get("featureCrossReferences") or []
        pubmed_ids, evidence_json = evidence_text(evidences)
        feature_xref_ids, feature_xrefs_json = feature_xref_text(feature_xrefs)

        rows.append(
            {
                "accession": accession,
                "feature_id": feature.get("featureId", ""),
                "feature_type_raw": feature.get("type", ""),
                "feature_group": feature_group(feature),
                "start": start,
                "end": end,
                "start_modifier": location_value(location, "start", "modifier"),
                "end_modifier": location_value(location, "end", "modifier"),
                "description": feature.get("description", ""),
                "sequence_segment": sequence_slice(sequence, start, end),
                "original_sequence": original_sequence,
                "alternative_sequence": alternative_sequence,
                "pubmed_ids": pubmed_ids,
                "feature_xref_ids": feature_xref_ids,
                "evidence_json": evidence_json,
                "feature_xrefs_json": feature_xrefs_json,
            }
        )

    return sorted(
        rows,
        key=lambda row: (
            int(row["start"]) if row["start"] else 10**9,
            int(row["end"]) if row["end"] else 10**9,
            row["feature_type_raw"],
            row["feature_id"],
        ),
    )


def build_xref_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    accession = data.get("primaryAccession", "")

    for xref in data.get("uniProtKBCrossReferences") or []:
        rows.append(
            {
                "accession": accession,
                "source_record": f"{accession}.json",
                "database": xref.get("database", ""),
                "database_id": xref.get("id", ""),
                "linked_name": choose_linked_name(xref),
                "note": build_note(xref),
                "properties_json": compact_json(xref.get("properties") or []),
            }
        )

    return sorted(rows, key=lambda row: (row["database"], row["database_id"]))


def build_variant_seed_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    accession = data.get("primaryAccession", "")
    sequence = (data.get("sequence") or {}).get("value", "")

    for feature in data.get("features") or []:
        if feature.get("type") != "Natural variant":
            continue

        location = feature.get("location") or {}
        start = location_value(location, "start", "value")
        end = location_value(location, "end", "value")
        if not start or not end or start != end:
            continue

        original_sequence, alternative_sequence = alt_sequence_text(feature.get("alternativeSequence"))
        if not original_sequence:
            original_sequence = sequence_slice(sequence, start, end)

        evidences = feature.get("evidences") or []
        feature_xrefs = feature.get("featureCrossReferences") or []
        pubmed_ids, _ = evidence_text(evidences)
        feature_xref_ids, _ = feature_xref_text(feature_xrefs)
        dbsnp_ids = []
        for item in feature_xrefs:
            if item.get("database") == "dbSNP" and item.get("id"):
                dbsnp_ids.append(str(item["id"]))

        rows.append(
            {
                "accession": accession,
                "feature_id": feature.get("featureId", ""),
                "position": start,
                "ref_aa": original_sequence,
                "alt_aa": alternative_sequence,
                "variant_notation": f"{original_sequence}{start}{alternative_sequence}",
                "description": feature.get("description", ""),
                "dbsnp_ids": "|".join(dbsnp_ids),
                "feature_xref_ids": feature_xref_ids,
                "pubmed_ids": pubmed_ids,
            }
        )

    return sorted(rows, key=lambda row: (int(row["position"]), row["alt_aa"], row["feature_id"]))


def main() -> None:
    root = repo_root()
    json_path = ensure_raw_inputs(root)
    output_dir = processed_dir(root)
    data = load_uniprot_json(json_path)

    write_csv(
        output_dir / "tdp43_base.csv",
        [
            "accession",
            "entry_name",
            "gene_name",
            "protein_name",
            "organism",
            "taxon_id",
            "length",
            "sequence",
            "reviewed_status",
            "entry_type",
            "cross_reference_count",
            "cross_reference_databases",
            "cross_references_json",
        ],
        [build_base_row(data)],
    )
    write_csv(
        output_dir / "tdp43_uniprot_features.csv",
        [
            "accession",
            "feature_id",
            "feature_type_raw",
            "feature_group",
            "start",
            "end",
            "start_modifier",
            "end_modifier",
            "description",
            "sequence_segment",
            "original_sequence",
            "alternative_sequence",
            "pubmed_ids",
            "feature_xref_ids",
            "evidence_json",
            "feature_xrefs_json",
        ],
        build_feature_rows(data),
    )
    write_csv(
        output_dir / "tdp43_xrefs.csv",
        [
            "accession",
            "source_record",
            "database",
            "database_id",
            "linked_name",
            "note",
            "properties_json",
        ],
        build_xref_rows(data),
    )
    write_csv(
        output_dir / "tdp43_variant_seed.csv",
        [
            "accession",
            "feature_id",
            "position",
            "ref_aa",
            "alt_aa",
            "variant_notation",
            "description",
            "dbsnp_ids",
            "feature_xref_ids",
            "pubmed_ids",
        ],
        build_variant_seed_rows(data),
    )

    print(f"Wrote: {output_dir / 'tdp43_base.csv'}")
    print(f"Wrote: {output_dir / 'tdp43_uniprot_features.csv'}")
    print(f"Wrote: {output_dir / 'tdp43_xrefs.csv'}")
    print(f"Wrote: {output_dir / 'tdp43_variant_seed.csv'}")


if __name__ == "__main__":
    main()
