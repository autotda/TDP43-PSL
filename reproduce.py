"""Rebuild the TDP-43 graphs, reproduce the analyses, and check the retained results."""
import argparse
import contextlib
import hashlib
import importlib
import importlib.metadata
import io
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))

from analysis import DATA, OUT, REFERENCE, ROOT, from_spectra, read_rows, save_json, save_rows
import dynamics
import robustness


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true", help="Solve all four static panels with PETLS")
    parser.add_argument("--extended", action="store_true", help="Also recompute ablations and five filtration/amplitude settings")
    parser.add_argument("--feature-shuffles", type=int, default=0, metavar="N", help="Regenerate the first N feature shuffles (0 to 50) with PETLS")
    parser.add_argument("--dcd-frames", type=int, default=0, metavar="N", help="Recompute PETLS for the first N frames per trajectory; 425 covers all")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1, help="Parallel DCD projections and feature shuffles")
    parser.add_argument("--md-steps", type=int, default=0, help="Optional new integration; zero skips all MD")
    parser.add_argument("--md-case", default="A315T_CTD_LCD_protein_only_cpu_probe100k", help="Folder name under data/trajectories")
    parser.add_argument("--md-only", action="store_true", help="Run only the selected positive-length MD job")
    parser.add_argument("--figure", action="store_true", help="Render the study workflow")
    args = parser.parse_args()
    if not 0 <= args.feature_shuffles <= 50 or not 0 <= args.dcd_frames <= 425 or args.md_steps < 0:
        parser.error("Invalid replicate, frame or step count")
    if args.md_only and (not args.md_steps or args.native or args.extended or args.feature_shuffles or args.dcd_frames or args.figure):
        parser.error("--md-only requires --md-steps N and no analysis switches")
    if not __debug__:
        parser.error("Run without -O; this analysis uses consistency checks")
    args.native = args.native or args.extended
    return args


def inputs():
    files = json.loads((ROOT / "data_checksums.json").read_text(encoding="utf-8"))
    for relative, expected in files.items():
        path = ROOT / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input hash mismatch: {relative}")
    return len(files)


def graph():
    stages = [
        "extract_tdp43_uniprot", "fetch_tdp43_phase1_external", "build_tdp43_residue_annotation",
        "build_tdp43_mutation_panel", "build_tdp43_structure_manifest", "build_tdp43_conformer_manifest",
        "build_tdp43_model_ready_nodes", "build_tdp43_model_ready_edges",
    ]
    for stage in stages:
        with contextlib.redirect_stdout(io.StringIO()):
            importlib.import_module(stage).main()
    tables = []
    for kind, size in (("nodes", 2070), ("edges", 19407)):
        name = f"tdp43_model_ready_{kind}.csv"
        actual = read_rows(OUT / "processed" / name)
        if len(actual) != size or actual != read_rows(DATA / "frozen" / name):
            raise ValueError(f"Rebuilt table differs from the frozen input: {name}")
        tables.append(actual)
    print("Rebuilt the residue graph: 2070 nodes, 19407 edges. Both tables match.", flush=True)
    return tables


def controls(nodes, edges):
    import baseline
    import ph_proxy
    result = {}
    for method, column in [(baseline, "baseline_score_0_100"), (ph_proxy, "ph_score_0_100")]:
        features = method.build_feature_rows(nodes, edges)
        rows = method.build_score_rows(features)
        save_rows(OUT / f"{method.__name__}_features.csv", features)
        save_rows(OUT / f"{method.__name__}_scores.csv", rows)
        result[method.__name__] = {row["construct_id"]: float(row[column]) for row in rows if row["run_id"] == "all_runs_mean"}
    return result


def analysis(args):
    nodes, edges = graph()
    report = {"nodes": len(nodes), "edges": len(edges)}
    literature = read_rows(REFERENCE / "literature_evidence_by_assay.csv")
    report["literature"] = dict(rows=len(literature), studies=len({row["doi"] for row in literature}))
    if report["literature"] != {"rows": 17, "studies": 11}:
        raise ValueError("Unexpected literature panel")
    archived = json.loads((REFERENCE / "direct_pl_spectra.json").read_text(encoding="utf-8"))
    if args.native:
        import native
        spectra = native.panel(nodes, edges)
        save_json(OUT / "native_spectra.json", spectra)
        report["max_abs_spectral_difference"] = native.compare(spectra, archived)
        report["additional_controls"] = controls(nodes, edges)
    else:
        spectra = archived
    records, report["static"] = from_spectra(spectra)
    print("M337V [score, bootstrap first-rank frequency]:", report["static"]["M337V"], flush=True)
    report["sensitivity"] = robustness.sensitivity(records, nodes, edges)
    report["nulls"] = robustness.null_checks(records, nodes, edges, args.feature_shuffles, args.workers)
    report["dynamics"] = dynamics.run(nodes, args.dcd_frames, args.workers)
    if args.extended:
        import parameters
        report["drivers"] = native.ablations(nodes, edges)
        report["parameters"] = parameters.run(nodes, edges)
    if args.figure:
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "scripts/plot_workflow.py")], check=True)
    return report


def main():
    args = arguments()
    OUT.mkdir(parents=True, exist_ok=True)
    version = importlib.metadata.version
    filename = "md_verified.json" if args.md_only else "verified.json"
    report = dict(status="running", options=vars(args), python=sys.version.split()[0],
                  versions={"numpy": version("numpy"), "PyYAML": version("PyYAML")})
    save_json(OUT / filename, report)
    report["files_verified"] = inputs()
    if not args.md_only:
        if args.native or args.feature_shuffles or args.dcd_frames or args.figure:
            report["versions"].update({name: version(name) for name in ["petls", "gudhi", "scipy"]})
        report.update(analysis(args))
    if args.md_steps:
        import md
        report["versions"]["OpenMM"] = version("OpenMM")
        report["new_integration"] = md.run(args.md_case, args.md_steps)
    report["status"] = "passed"
    save_json(OUT / filename, report)
    print(f"Checks passed: results/{filename}")


if __name__ == "__main__":
    main()
