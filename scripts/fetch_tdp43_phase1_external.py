from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Iterable



ACCESSION = "Q13148"
GENE_NAME = "TARDBP"
UNIPROT_JSON = "Q13148.json"
THREE_TO_ONE = {
    "Ala": "A",
    "Arg": "R",
    "Asn": "N",
    "Asp": "D",
    "Cys": "C",
    "Gln": "Q",
    "Glu": "E",
    "Gly": "G",
    "His": "H",
    "Ile": "I",
    "Leu": "L",
    "Lys": "K",
    "Met": "M",
    "Phe": "F",
    "Pro": "P",
    "Ser": "S",
    "Thr": "T",
    "Trp": "W",
    "Tyr": "Y",
    "Val": "V",
    "Ter": "*",
    "Sec": "U",
    "Pyl": "O",
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def raw_dir(root: Path) -> Path:
    path = root / "data" / "raw"
    path.mkdir(parents=True, exist_ok=True)
    return path


def raw_external_dir(root: Path) -> Path:
    path = raw_dir(root) / "external"
    path.mkdir(parents=True, exist_ok=True)
    return path


def processed_dir(root: Path) -> Path:
    path = root / "results" / "processed"
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_uniprot_json(root: Path) -> dict[str, Any]:
    path = raw_dir(root) / UNIPROT_JSON
    if not path.exists():
        raise FileNotFoundError(f"Missing UniProt JSON file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compact_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def chunked(values: list[str], size: int) -> Iterable[list[str]]:
    for index in range(0, len(values), size):
        yield values[index : index + size]


def pmid_list(text: str) -> str:
    return "|".join(re.findall(r"\b\d{6,9}\b", text or ""))


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def parse_range(text: str) -> tuple[str, str]:
    match = re.search(r"(\d+)\s*-\s*(\d+)", text or "")
    if not match:
        return "", ""
    return match.group(1), match.group(2)


def parse_phasepro_segments(segment_text: str, boundaries_text: str) -> list[tuple[str, str, str]]:
    labels = [item.strip() for item in (segment_text or "").strip().split(";") if item.strip()]
    bounds = [item.strip() for item in (boundaries_text or "").strip().split(";") if item.strip()]
    rows = []
    for label, bound in zip(labels, bounds):
        start, end = parse_range(bound)
        rows.append((label, start, end))
    return rows


def parse_phasepro_variant_notation(text: str) -> dict[str, str]:
    value = (text or "").strip()
    simple = re.fullmatch(r"([A-Z*])(\d+)([A-Z*=])", value)
    if simple:
        return {
            "position": simple.group(2),
            "start": simple.group(2),
            "end": simple.group(2),
            "ref_aa": simple.group(1),
            "alt_aa": simple.group(3),
        }

    deletion_range = re.fullmatch(r"([A-Z*])(\d+)_([A-Z*])(\d+)del", value)
    if deletion_range:
        return {
            "position": deletion_range.group(2),
            "start": deletion_range.group(2),
            "end": deletion_range.group(4),
            "ref_aa": "",
            "alt_aa": "del",
        }

    return {"position": "", "start": "", "end": "", "ref_aa": "", "alt_aa": ""}


def parse_protein_hgvs(raw_hgvs: str) -> dict[str, str]:
    protein_hgvs = (raw_hgvs or "").strip()
    if not protein_hgvs:
        return {"protein_hgvs": "", "position": "", "start": "", "end": "", "ref_aa": "", "alt_aa": ""}

    simple_one_letter = re.fullmatch(r"([A-Z*])(\d+)([A-Z*=])", protein_hgvs)
    if simple_one_letter:
        return {
            "protein_hgvs": protein_hgvs,
            "position": simple_one_letter.group(2),
            "start": simple_one_letter.group(2),
            "end": simple_one_letter.group(2),
            "ref_aa": simple_one_letter.group(1),
            "alt_aa": simple_one_letter.group(3),
        }

    exact = re.fullmatch(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|Ter|\*|=)", protein_hgvs)
    if exact:
        return {
            "protein_hgvs": protein_hgvs,
            "position": exact.group(2),
            "start": exact.group(2),
            "end": exact.group(2),
            "ref_aa": THREE_TO_ONE.get(exact.group(1), ""),
            "alt_aa": THREE_TO_ONE.get(exact.group(3), exact.group(3)),
        }

    frameshift = re.fullmatch(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})fs\*?\d*", protein_hgvs)
    if frameshift:
        return {
            "protein_hgvs": protein_hgvs,
            "position": frameshift.group(2),
            "start": frameshift.group(2),
            "end": frameshift.group(2),
            "ref_aa": THREE_TO_ONE.get(frameshift.group(1), ""),
            "alt_aa": f"{THREE_TO_ONE.get(frameshift.group(3), '')}fs",
        }

    deletion_range = re.fullmatch(r"p\.([A-Z][a-z]{2})(\d+)_([A-Z][a-z]{2})(\d+)del", protein_hgvs)
    if deletion_range:
        return {
            "protein_hgvs": protein_hgvs,
            "position": deletion_range.group(2),
            "start": deletion_range.group(2),
            "end": deletion_range.group(4),
            "ref_aa": "",
            "alt_aa": "del",
        }

    deletion = re.fullmatch(r"p\.([A-Z][a-z]{2})(\d+)del", protein_hgvs)
    if deletion:
        return {
            "protein_hgvs": protein_hgvs,
            "position": deletion.group(2),
            "start": deletion.group(2),
            "end": deletion.group(2),
            "ref_aa": THREE_TO_ONE.get(deletion.group(1), ""),
            "alt_aa": "del",
        }

    position_match = re.search(r"(\d+)", protein_hgvs)
    position = position_match.group(1) if position_match else ""
    return {
        "protein_hgvs": protein_hgvs,
        "position": position,
        "start": position,
        "end": position,
        "ref_aa": "",
        "alt_aa": "",
    }


def extract_protein_hgvs_from_title(title: str) -> str:
    match = re.search(r"\((p\.[^)]+)\)", title or "")
    return match.group(1) if match else ""


def parse_pdb_chain_mappings(text: str) -> list[dict[str, str]]:
    mappings = []
    for chunk in re.split(r"\s*,\s*", text or ""):
        part = chunk.strip()
        if not part or "=" not in part:
            continue
        chain_ids, residues = part.split("=", 1)
        start, end = parse_range(residues)
        mappings.append({"chain_ids": chain_ids.strip(), "start": start, "end": end})
    return mappings


def classify_plddt(score: float) -> str:
    if score >= 90:
        return "very_high"
    if score >= 70:
        return "confident"
    if score >= 50:
        return "low"
    return "very_low"


def normalize_af_category(category: str, score: float) -> str:
    mapping = {
        "D": "very_low",
        "L": "low",
        "M": "confident",
        "H": "very_high",
    }
    return mapping.get(category, classify_plddt(score))


def base_entry_row(
    accession: str,
    database: str,
    database_id: str,
    record_type: str,
    display_name: str,
    source_url: str,
    evidence_source: str = "",
    evidence_id: str = "",
    evidence_method: str = "",
    note: str = "",
    extra_json: str = "",
) -> dict[str, Any]:
    return {
        "accession": accession,
        "database": database,
        "database_id": database_id,
        "record_type": record_type,
        "display_name": display_name,
        "source_url": source_url,
        "evidence_source": evidence_source,
        "evidence_id": evidence_id,
        "evidence_method": evidence_method,
        "note": note,
        "extra_json": extra_json,
    }


def base_mapping_row(
    accession: str,
    database: str,
    database_id: str,
    record_type: str,
    source_url: str,
    position: str = "",
    start: str = "",
    end: str = "",
    ref_aa: str = "",
    alt_aa: str = "",
    chain_ids: str = "",
    label: str = "",
    annotation: str = "",
    evidence_source: str = "",
    evidence_id: str = "",
    evidence_method: str = "",
    note: str = "",
    extra_json: str = "",
) -> dict[str, Any]:
    return {
        "accession": accession,
        "database": database,
        "database_id": database_id,
        "record_type": record_type,
        "position": position,
        "start": start,
        "end": end,
        "ref_aa": ref_aa,
        "alt_aa": alt_aa,
        "chain_ids": chain_ids,
        "label": label,
        "annotation": annotation,
        "evidence_source": evidence_source,
        "evidence_id": evidence_id,
        "evidence_method": evidence_method,
        "source_url": source_url,
        "note": note,
        "extra_json": extra_json,
    }


def disprot_id_from_uniprot(uniprot_data: dict[str, Any]) -> str:
    for xref in uniprot_data.get("uniProtKBCrossReferences") or []:
        if xref.get("database") == "DisProt" and xref.get("id"):
            return str(xref["id"])
    raise ValueError("DisProt cross-reference not found in UniProt JSON")


def pdb_xrefs_from_uniprot(uniprot_data: dict[str, Any]) -> list[dict[str, Any]]:
    return [xref for xref in uniprot_data.get("uniProtKBCrossReferences") or [] if xref.get("database") == "PDB"]


def fetch_disprot(
    raw_external: Path, accession: str, disprot_id: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    payload = snapshot(raw_external / f"disprot_{disprot_id}.json")

    entries = [
        base_entry_row(
            accession=accession,
            database="DisProt",
            database_id=disprot_id,
            record_type="entry",
            display_name=payload.get("name", disprot_id),
            source_url=f"https://disprot.org/{disprot_id}",
            evidence_source="DisProt",
            evidence_id=disprot_id,
            note=f"disorder_content={payload.get('disorder_content', '')}; regions={len(payload.get('regions', []))}",
            extra_json=compact_json(
                {
                    "dataset": payload.get("dataset"),
                    "organism": payload.get("organism"),
                    "length": payload.get("length"),
                    "genes": payload.get("genes"),
                }
            ),
        )
    ]

    mappings: list[dict[str, Any]] = []
    for region in payload.get("regions") or []:
        mappings.append(
            base_mapping_row(
                accession=accession,
                database="DisProt",
                database_id=disprot_id,
                record_type="region",
                position="",
                start=str(region.get("start", "")),
                end=str(region.get("end", "")),
                label=region.get("term_name", ""),
                annotation=region.get("term_namespace", ""),
                evidence_source=region.get("reference_source", ""),
                evidence_id=str(region.get("reference_id", "")),
                evidence_method=region.get("ec_name", ""),
                source_url=f"https://disprot.org/{disprot_id}",
                note=normalize_whitespace(" ".join(item.get("text", "") for item in region.get("statement") or [])),
                extra_json=compact_json(region),
            )
        )

    for feature_group, items in (payload.get("features") or {}).items():
        for item in items or []:
            mappings.append(
                base_mapping_row(
                    accession=accession,
                    database="DisProt",
                    database_id=disprot_id,
                    record_type="feature",
                    start=str(item.get("start", "")),
                    end=str(item.get("end", "")),
                    label=item.get("name", ""),
                    annotation=feature_group,
                    evidence_source="DisProt feature",
                    evidence_id=str(item.get("id", "")),
                    source_url=f"https://disprot.org/{disprot_id}",
                    extra_json=compact_json(item),
                )
            )

    return entries, mappings


def fetch_phasepro(
    raw_external: Path, accession: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    entry_url = f"https://phasepro.elte.hu/entry/{accession}"
    payload = snapshot(raw_external.parent.parent / "reference" / "phasepro_annotations.json")

    database_id = accession
    entries = [
        base_entry_row(
            accession=accession,
            database="PhaSePro",
            database_id=database_id,
            record_type="entry",
            display_name=payload.get("common_name") or payload.get("name") or accession,
            source_url=entry_url,
            evidence_source="PhaSePro",
            evidence_id=str(payload.get("phase_id") or payload.get("id") or accession),
            note=normalize_whitespace(payload.get("forms", "")),
            extra_json=compact_json(
                {
                    "phase_id": payload.get("phase_id"),
                    "id": payload.get("id"),
                    "segment": payload.get("segment"),
                    "boundaries": payload.get("boundaries"),
                    "pmids": pmid_list(payload.get("pmids", "")),
                }
            ),
        )
    ]

    mappings: list[dict[str, Any]] = []
    for label, start, end in parse_phasepro_segments(payload.get("segment", ""), payload.get("boundaries", "")):
        mappings.append(
            base_mapping_row(
                accession=accession,
                database="PhaSePro",
                database_id=database_id,
                record_type="region",
                start=start,
                end=end,
                label=label,
                annotation="phase_separation_segment",
                evidence_source="PMID",
                evidence_id=payload.get("region_ref", ""),
                evidence_method="PhaSePro curated segment",
                source_url=entry_url,
                note=normalize_whitespace(payload.get("description", "")),
                extra_json=compact_json(
                    {
                        "determinants": payload.get("determinants"),
                        "forms": payload.get("forms"),
                        "organelles": payload.get("organelles"),
                    }
                ),
            )
        )

    for annotation in payload["variants"]:
        variant = annotation["variant"]
        parsed_variant = parse_phasepro_variant_notation(variant)
        mappings.append(
            base_mapping_row(
                accession=accession,
                database="PhaSePro",
                database_id=database_id,
                record_type="variant",
                position=parsed_variant["position"],
                start=parsed_variant["start"],
                end=parsed_variant["end"],
                ref_aa=parsed_variant["ref_aa"],
                alt_aa=parsed_variant["alt_aa"],
                label=variant,
                annotation="",
                evidence_source="PMID",
                evidence_id=annotation["pmid"],
                evidence_method="PhaSePro disease annotation",
                source_url=entry_url,
                note="",
                extra_json="{}",
            )
        )

    return entries, mappings


def fetch_alphafold(
    raw_external: Path, accession: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    prediction_url = f"https://alphafold.ebi.ac.uk/api/prediction/{accession}"
    payload = snapshot(raw_external / f"alphafold_{accession}_prediction.json")
    confidence = snapshot(raw_external / f"alphafold_{accession}_confidence.json")

    database_id = payload.get("entryId", accession)
    entries = [
        base_entry_row(
            accession=accession,
            database="AlphaFoldDB",
            database_id=database_id,
            record_type="entry",
            display_name=payload.get("uniprotDescription", accession),
            source_url=f"https://alphafold.ebi.ac.uk/entry/{accession}",
            evidence_source="AlphaFoldDB",
            evidence_id=database_id,
            evidence_method=payload.get("toolUsed", ""),
            note=f"global_plddt={payload.get('globalMetricValue', '')}; model_created={payload.get('modelCreatedDate', '')}",
            extra_json=compact_json(
                {
                    "providerId": payload.get("providerId"),
                    "latestVersion": payload.get("latestVersion"),
                    "cifUrl": payload.get("cifUrl"),
                    "pdbUrl": payload.get("pdbUrl"),
                    "paeDocUrl": payload.get("paeDocUrl"),
                }
            ),
        )
    ]

    residue_numbers = confidence.get("residueNumber") or []
    confidence_scores = confidence.get("confidenceScore") or []
    categories = confidence.get("confidenceCategory") or []
    mappings = []
    for residue_number, score, category in zip(residue_numbers, confidence_scores, categories):
        score_value = float(score)
        category_name = normalize_af_category(str(category), score_value)
        mappings.append(
            base_mapping_row(
                accession=accession,
                database="AlphaFoldDB",
                database_id=database_id,
                record_type="residue_confidence",
                position=str(residue_number),
                start=str(residue_number),
                end=str(residue_number),
                label=category_name,
                annotation=f"plddt={score_value:.2f}",
                evidence_source="AlphaFoldDB",
                evidence_id=database_id,
                evidence_method="pLDDT confidence",
                source_url=f"https://alphafold.ebi.ac.uk/entry/{accession}",
                extra_json=compact_json({"plddt": score_value, "af_category_code": category}),
            )
        )

    return entries, mappings


def fetch_clinvar(
    raw_external: Path, accession: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    aggregated_result = snapshot(raw_external / f"clinvar_{GENE_NAME}_esummary.json")

    entries: list[dict[str, Any]] = []
    mappings: list[dict[str, Any]] = []
    for uid in aggregated_result.get("uids", []):
        record = aggregated_result[uid]
        database_id = record.get("accession", uid)
        title = record.get("title", "")
        protein_hgvs = record.get("protein_change", "") or extract_protein_hgvs_from_title(title)
        parsed_hgvs = parse_protein_hgvs(protein_hgvs)
        germline = record.get("germline_classification") or {}
        review_status = germline.get("review_status", "")
        classification = germline.get("description", "")
        traits = "; ".join(item.get("trait_name", "") for item in germline.get("trait_set", []) if item.get("trait_name"))
        note = normalize_whitespace(
            f"classification={classification}; review_status={review_status}; traits={traits}; consequences={','.join(record.get('molecular_consequence_list') or [])}"
        )

        entries.append(
            base_entry_row(
                accession=accession,
                database="ClinVar",
                database_id=database_id,
                record_type="variant_entry",
                display_name=title,
                source_url=f"https://www.ncbi.nlm.nih.gov/clinvar/variation/{uid}/",
                evidence_source="ClinVar",
                evidence_id=database_id,
                evidence_method=review_status,
                note=note,
                extra_json=compact_json(
                    {
                        "uid": uid,
                        "title": title,
                        "protein_change": protein_hgvs,
                        "genes": record.get("genes"),
                        "molecular_consequence_list": record.get("molecular_consequence_list"),
                    }
                ),
            )
        )

        mappings.append(
            base_mapping_row(
                accession=accession,
                database="ClinVar",
                database_id=database_id,
                record_type="variant",
                position=parsed_hgvs["position"],
                start=parsed_hgvs["start"],
                end=parsed_hgvs["end"],
                ref_aa=parsed_hgvs["ref_aa"],
                alt_aa=parsed_hgvs["alt_aa"],
                label=parsed_hgvs["protein_hgvs"] or title,
                annotation=classification,
                evidence_source="ClinVar",
                evidence_id=database_id,
                evidence_method=review_status,
                source_url=f"https://www.ncbi.nlm.nih.gov/clinvar/variation/{uid}/",
                note=note,
                extra_json=compact_json(
                    {
                        "uid": uid,
                        "title": title,
                        "traits": germline.get("trait_set"),
                        "protein_change": parsed_hgvs["protein_hgvs"],
                    }
                ),
            )
        )

    return entries, mappings


def fetch_pdb(
    raw_external: Path, accession: str, pdb_xrefs: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    entry_cache = snapshot(raw_external / f"pdb_{accession}_entries.json")

    entries: list[dict[str, Any]] = []
    mappings: list[dict[str, Any]] = []
    for xref in pdb_xrefs:
        pdb_id = xref.get("id", "")
        payload = entry_cache.get(pdb_id) or {}
        properties = {item.get("key"): item.get("value") for item in (xref.get("properties") or []) if item.get("key")}
        title = ((payload.get("struct") or {}).get("title")) or pdb_id
        citation = ""
        citation_pmid = ""
        citation_doi = ""
        for item in payload.get("citation") or []:
            if item.get("rcsb_is_primary") == "Y" or not citation:
                citation = item.get("title", "")
                citation_pmid = str(item.get("pdbx_database_id_pub_med", "") or "")
                citation_doi = item.get("pdbx_database_id_doi", "") or ""
                if item.get("rcsb_is_primary") == "Y":
                    break

        entries.append(
            base_entry_row(
                accession=accession,
                database="PDB",
                database_id=pdb_id,
                record_type="structure_entry",
                display_name=title,
                source_url=f"https://www.rcsb.org/structure/{pdb_id}",
                evidence_source="RCSB PDB",
                evidence_id=pdb_id,
                evidence_method=((payload.get("rcsb_entry_info") or {}).get("experimental_method")) or "",
                note=normalize_whitespace(
                    f"resolution={properties.get('Resolution', '')}; chains={properties.get('Chains', '')}; citation_pmid={citation_pmid}; citation_doi={citation_doi}"
                ),
                extra_json=compact_json(
                    {
                        "uniprot_xref_properties": properties,
                        "citation_title": citation,
                        "citation_pmid": citation_pmid,
                        "citation_doi": citation_doi,
                    }
                ),
            )
        )

        for chain_mapping in parse_pdb_chain_mappings(properties.get("Chains", "")):
            mappings.append(
                base_mapping_row(
                    accession=accession,
                    database="PDB",
                    database_id=pdb_id,
                    record_type="chain_span",
                    start=chain_mapping["start"],
                    end=chain_mapping["end"],
                    chain_ids=chain_mapping["chain_ids"],
                    label=title,
                    annotation=properties.get("Method", ""),
                    evidence_source="RCSB PDB",
                    evidence_id=pdb_id,
                    evidence_method=properties.get("Method", ""),
                    source_url=f"https://www.rcsb.org/structure/{pdb_id}",
                    note=normalize_whitespace(
                        f"resolution={properties.get('Resolution', '')}; citation_pmid={citation_pmid}; citation_doi={citation_doi}"
                    ),
                    extra_json=compact_json(
                        {
                            "chains": properties.get("Chains", ""),
                            "citation_pmid": citation_pmid,
                            "citation_doi": citation_doi,
                        }
                    ),
                )
            )

    deduped_entries: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in entries:
        deduped_entries[(row["database"], row["database_id"], row["record_type"])] = row
    return list(deduped_entries.values()), mappings


def sort_entries(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: (row["database"], row["database_id"], row["record_type"], row["display_name"]))


def sort_mappings(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def key(row: dict[str, Any]) -> tuple[Any, ...]:
        position = int(row["position"]) if row["position"] else 10**9
        start = int(row["start"]) if row["start"] else 10**9
        end = int(row["end"]) if row["end"] else 10**9
        return (row["database"], row["database_id"], start, end, position, row["record_type"], row["label"])

    return sorted(rows, key=key)


def main() -> None:
    root = repo_root()
    raw_external = raw_external_dir(root)
    output_dir = processed_dir(root)
    uniprot_data = load_uniprot_json(root)
    accession = uniprot_data.get("primaryAccession", ACCESSION)
    disprot_id = disprot_id_from_uniprot(uniprot_data)
    pdb_xrefs = pdb_xrefs_from_uniprot(uniprot_data)

    all_entries: list[dict[str, Any]] = []
    all_mappings: list[dict[str, Any]] = []
    for fetcher in [
        lambda: fetch_disprot(raw_external, accession, disprot_id),
        lambda: fetch_phasepro(raw_external, accession),
        lambda: fetch_alphafold(raw_external, accession),
        lambda: fetch_clinvar(raw_external, accession),
        lambda: fetch_pdb(raw_external, accession, pdb_xrefs),
    ]:
        entries, mappings = fetcher()
        all_entries.extend(entries)
        all_mappings.extend(mappings)

    write_csv(
        output_dir / "tdp43_external_entries.csv",
        [
            "accession",
            "database",
            "database_id",
            "record_type",
            "display_name",
            "source_url",
            "evidence_source",
            "evidence_id",
            "evidence_method",
            "note",
            "extra_json",
        ],
        sort_entries(all_entries),
    )
    write_csv(
        output_dir / "tdp43_external_position_map.csv",
        [
            "accession",
            "database",
            "database_id",
            "record_type",
            "position",
            "start",
            "end",
            "ref_aa",
            "alt_aa",
            "chain_ids",
            "label",
            "annotation",
            "evidence_source",
            "evidence_id",
            "evidence_method",
            "source_url",
            "note",
            "extra_json",
        ],
        sort_mappings(all_mappings),
    )

    print(f"Wrote: {output_dir / 'tdp43_external_entries.csv'}")
    print(f"Wrote: {output_dir / 'tdp43_external_position_map.csv'}")


if __name__ == "__main__":
    main()
