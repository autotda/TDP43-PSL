import argparse
import csv
import hashlib
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import MDAnalysis as mda
import networkx as nx
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from MDAnalysis.analysis.dssp import DSSP
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from native import make_restriction


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/reference"
MODEL = ROOT / "data/raw/external/AF-Q13148-F1-model_v6.pdb"
WIDTH, HEIGHT = 468, 474
COLUMNS = (166, 284, 402)
INK, DETAIL = "#12242a", "#334952"
MINT, ARROW = "#d9eee4", "#a21a60"
BLUE, JADE, GOLD = "#1179b8", "#108c72", "#f8ca15"
BLUES = LinearSegmentedColormap.from_list("operator", ["#f7fbfe", "#a7d5ec", "#4196ca", "#1c5a9a", "#123262"])


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_panel():
    tables = []
    for name in ("tdp43_model_ready_nodes.csv", "tdp43_model_ready_edges.csv"):
        source = ROOT / "data/frozen" / name
        tables.append([row for row in read_table(source) if row["construct_id"] == "M337V"])
    nodes = {int(row["residue_index"]): row for row in tables[0]}
    edges = {(int(row["source_residue_index"]), int(row["target_residue_index"])): row for row in tables[1]}
    assert len(nodes) == 414 and len(edges) == 3883 and nodes[337]["node_residue_aa"] == "V"
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == "bc613cf7e5082034080715b783822b76348204cc79b469a36fa2ad39583fe4cb"
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="1 A\\^3 CRYST1.*")
        warnings.filterwarnings("ignore", message="Reader has no dt.*")
        model = mda.Universe(str(MODEL))
        assignment = DSSP(model).run().results.dssp[0]
    carbons = model.select_atoms("name CA")
    assert model.residues.sequence(format="string") == "".join(nodes[index]["wt_residue_aa"] for index in range(1, 415))
    np.testing.assert_allclose(carbons.tempfactors, [float(nodes[index]["alphafold_plddt"]) for index in range(1, 415)], atol=1e-4)
    scores = {row["construct"]: float(row["score"]) for row in read_table(DATA / "static_baseline.csv")}
    runs = read_table(DATA / "static_run_scores.csv")
    for variant, value in scores.items():
        parts = [float(row["raw_delta"]) for row in runs if row["construct"] == variant]
        assert len(parts) == 2 and abs(50 + 25 * np.mean(parts) - value) < 1e-8
    return carbons.positions, assignment, nodes, edges, scores


def ctd_examples(nodes, edges):
    records = json.loads((DATA / "direct_pl_spectra.json").read_text(encoding="utf-8-sig"))
    records = [row for row in records if row["model"] == "labeled_psl" and row["scope"] == "ctd"
               and row["construct_id"] == "M337V" and row["dim"] == 0 and row["filtration_a"] < row["filtration_b"]]
    assert [row["filtration_b"] for row in records] == [0.1, 0.2, 0.35]
    restriction = make_restriction()
    tree = SimpleNamespace(extra_data={**{(key,): row for key, row in nodes.items()}, **edges})
    examples = []
    for record, count in zip(records, [282, 1956, 2361], strict=True):
        pairs = [pair for pair, row in edges.items() if pair[0] >= 267 and float(row["filtration_value"]) <= record["filtration_b"]]
        assert len(pairs) == count
        incidence = np.zeros((len(pairs), 148))
        for index, pair in enumerate(pairs):
            for sign, vertex in zip((-1, 1), pair, strict=True):
                incidence[index, vertex - 267] = sign * restriction([vertex], pair, tree)
        laplacian = incidence.T @ incidence
        spectrum = np.asarray(record["eigenvalues"])
        np.testing.assert_allclose(np.linalg.eigvalsh(laplacian), spectrum, atol=1e-3, rtol=0)
        examples.append((record["filtration_b"], pairs, np.abs(laplacian[64:77, 64:77]), spectrum))
    return examples


def label(axis, left, top, text, size=8.5, bold=False, color=INK, align="center"):
    return axis.text(left, top, text, ha=align, va="center", fontsize=size, color=color,
                     fontweight="bold" if bold else "normal", linespacing=1.12)


def arrow(axis, start, end, color=ARROW, width=1.5, head=6):
    tip = np.array(end, dtype=float)
    origin = np.array(start, dtype=float)
    direction = (tip - origin) / np.linalg.norm(tip - origin)
    normal = np.array([-direction[1], direction[0]])
    neck = tip - direction * head
    half = width / 2
    outline = [origin + normal * half, neck + normal * half, neck + normal * head * .43, tip,
               neck - normal * head * .43, neck - normal * half, origin - normal * half]
    axis.add_patch(Polygon(outline, facecolor=color, edgecolor="none"))


def stage(axis, center, title, subtitle):
    axis.add_patch(FancyBboxPatch((1, center - 17), 100, 34, boxstyle="round,pad=0,rounding_size=8",
                                 edgecolor="none", facecolor=MINT))
    label(axis, 51, center - 5.9, title, 9.2, True, "#103b33")
    label(axis, 51, center + 6.3, subtitle, 8.0, False, "#1e423b")


def fit_coordinates(coords, center, width, height, stretch=False):
    extent = np.ptp(coords, axis=0)
    scale = np.array((width, height)) / extent
    return (coords - coords.min(0) - extent / 2) * (scale if stretch else min(scale)) + center


def ribbon(axis, coords, secondary):
    residues = np.arange(len(coords))
    samples = np.linspace(0, residues[-1], 7 * residues[-1] + 1)
    curve = CubicSpline(residues, coords)(samples)
    tangents = np.gradient(curve[:, :2], axis=0)
    normals = tangents[:, ::-1] * [-1, 1] / np.maximum(.0001, np.linalg.norm(tangents, axis=1)[:, None])
    widths = np.full(len(residues), .50)
    widths[secondary == "H"] = 1.77
    widths[secondary == "E"] = 1.52
    for stop in np.flatnonzero((secondary == "E") & (np.roll(secondary, -1) != "E")):
        widths[stop] = 2.42
        widths[stop + 1] = .14
    radii = np.interp(samples, residues, widths)
    faces, tones = [], []
    depth = np.argsort(curve[:-1, 2])
    for index in depth:
        offset = normals[index:index + 2] * radii[index:index + 2, None]
        segment = curve[index:index + 2, :2]
        base = np.array([.04, .68, .51]) if samples[index] < 266 else np.array([.13, .65, .60])
        light = .81 + .16 * normals[index, 1] + .08 * normals[index, 0]
        for start, finish, shade in [(-1, -.42, .63), (-.42, .47, 1.08), (.47, 1, .82)]:
            dark, bright = segment + offset * start, segment + offset * finish
            faces.append([dark[0], dark[1], bright[1], bright[0]])
            tones.append(base * shade * light)
    axis.add_collection(PolyCollection(faces, facecolors=tones, edgecolors=tones, linewidths=.12, zorder=1))
    site = coords[336, :2]
    axis.add_patch(Circle(site, 7.3, ec=ARROW, fc="none", lw=.95, linestyle=(0, (2.3, 1.6))))
    axis.add_patch(Circle(site, 2.1, ec="white", fc=ARROW, lw=.55))


def network(axis, points, pairs, radius, width, panel=False):
    edges = np.asarray(pairs)
    hub = np.any(edges == 337, axis=1)
    segments = points[edges - 1]
    axis.add_collection(LineCollection(segments[~hub], colors=BLUE, linewidths=width, alpha=.38 if panel else .47))
    axis.scatter(*points.T, s=radius**2, color="#08568e", edgecolors="none", zorder=2)
    axis.add_collection(LineCollection(segments[hub], colors=GOLD, linewidths=.62, alpha=.91, zorder=3))
    axis.scatter(*points[336], s=19, color=ARROW, edgecolors="white", linewidths=.55, zorder=4)


def input_row(axis, coords, secondary, edges):
    coords = Rotation.random(random_state=49).apply(coords)
    coords[:, 1] *= -1
    for center, title in [(71, "A   TDP-43 (WT)"), (232, "Residue annotations"), (394, "B   M337V graph")]:
        label(axis, center, 8, title, 10.1, True)
    view = fit_coordinates(coords[:, :2], [0, 0], 126, 83)
    ribbon(axis, np.column_stack((view + [71, 57], coords[:, 2])), secondary)
    points = view + [232, 57]
    axis.scatter(*points[:266].T, s=3.65, color=BLUE, edgecolors="none")
    axis.scatter(*points[266:].T, s=4.25, color=JADE, edgecolors="none")
    axis.scatter(*points[[314, 330, 342]].T, s=14, color="#f18a14", edgecolors="white", linewidths=.35, zorder=3)
    axis.scatter(*points[336], s=20, color=ARROW, edgecolors="white", linewidths=.45, zorder=4)
    network(axis, view + [394, 57], list(edges), 1.1, .26)
    for left in (138, 300):
        arrow(axis, (left, 56), (left + 24, 56), INK, 1.05, 5.5)
    label(axis, 71, 108, "AlphaFold model · Q13148", 8.1)
    label(axis, 232, 108, "414 residues · 4 variant sites", 8.1)
    label(axis, 394, 108, "5 edge types · 3,883 edges", 8.1)
    for center, color, name in [(26, BLUE, "1–266"), (72, JADE, "CTD"), (112, "#f18a14", "Other variant sites"), (193, ARROW, "Site 337")]:
        axis.add_patch(Circle((center, 123), 2.35, fc=color, ec="none"))
        label(axis, center + 5, 123, name, 7.65, align="left")
    axis.plot([241, 254], [123, 123], color=GOLD, lw=1.9)
    label(axis, 259, 123, "Edges at site 337", 7.65, align="left")
    arrow(axis, (394, 115), (394, 132), head=5.7)


def matrix(axis, center, block):
    side = 59.8
    step = side / len(block)
    for (row, column), value in np.ndenumerate(block):
        color = BLUES(np.log1p(value) / np.log(71)) if value else "white"
        axis.add_patch(Rectangle((center - side / 2 + step * column, 246 + step * row), step, step,
                                 fc=color, ec="#93b1c8", lw=.20))
    axis.add_patch(Rectangle((center - side / 2, 246), side, side, fc="none", ec="#2d5875", lw=.45))


def histogram(axis, center, spectrum, first):
    left, bottom = center - 46, 370
    counts, bins = np.histogram(spectrum, bins=30, range=(0, 75))
    assert counts.sum() == 148 and max(counts) <= 45
    for tick in [0, 15, 30, 45]:
        height = bottom - tick
        if first:
            label(axis, left - 3.6, height, str(tick), 7.1, align="right")
        axis.plot([left - 1.7, left], [height, height], lw=.5, color=INK)
    for index, count in enumerate(counts):
        if count:
            axis.add_patch(Rectangle((left + index * 3 + .22, bottom - count), 2.65, count, lw=0, fc="#13744b"))
    axis.plot([left, left, left + 90], [bottom - 45, bottom, bottom], color=INK, lw=.54)
    for tick in [0, 25, 50, 75]:
        position = left + tick * 1.2
        axis.plot([position, position], [bottom, bottom + 2], color=INK, lw=.5)
        label(axis, position, bottom + 7.3, str(tick), 7.2)


def columns(axis, examples):
    graph = nx.Graph()
    graph.add_nodes_from(range(267, 415))
    graph.add_edges_from(examples[-1][1])
    layout = nx.spring_layout(graph, seed=7, iterations=8)
    coordinates = fit_coordinates(np.array([layout[vertex] for vertex in graph]), [0, 0], 98, 63, True)
    stage(axis, 178, "C   CTD filtration", "M337V · 267–414")
    stage(axis, 264, "D   Sheaf Laplacian", "Block: 331–343")
    stage(axis, 349, "PETLS spectra", "Degree 0 · counts")
    stage(axis, 416, "E   Static score", "Full length + CTD")
    for start, end in [(199, 242), (307, 327), (370, 394)]:
        arrow(axis, (51, start), (51, end), width=1.9, head=7.4)
    label(axis, 51, 148, r"$\rho_{v,e}=w_e A_v$", 9.6)
    label(axis, 51, 290, "Magnitude (log scale)", 7.8)
    for index in range(76):
        axis.add_patch(Rectangle((13 + index, 296), 1.03, 4.3, fc=BLUES(index / 75), ec="none"))
    for tick in (0, 1, 10, 70):
        label(axis, 13 + 75 * np.log1p(tick) / np.log(71), 305.8, str(tick), 6.9)
    for center, (bound, pairs, block, spectrum) in zip(COLUMNS, examples, strict=True):
        label(axis, center, 141, f"Threshold {bound:.2f}", 9, True)
        full = np.vstack((np.full((266, 2), np.nan), coordinates + [center, 184]))
        network(axis, full, pairs, 1.65, .28, True)
        label(axis, center, 225, f"{len(pairs):,} edges", 8.25)
        arrow(axis, (center, 232), (center, 242), width=1.1, head=4.5)
        matrix(axis, center, block)
        arrow(axis, (center, 310), (center, 321), width=1.1, head=4.5)
        histogram(axis, center, spectrum, center == COLUMNS[0])
    for start in (218, 336):
        arrow(axis, (start, 184), (start + 14, 184), INK, .9, 4.4)
    label(axis, 283, 390, "Eigenvalue", 8.0)


def summary(axis, scores):
    ordered = sorted(scores, key=scores.get)
    assert ordered == ["WT", "A315T", "Q343R", "Q331K", "M337V"]
    palette = LinearSegmentedColormap.from_list("scores", ["#fff6e9", "#fdc17c", "#ee843c", "#b43c16"])
    for index, variant in enumerate(ordered):
        left = 113 + index * 71
        label(axis, left + 34, 405, variant, 8.7, True)
        score = scores[variant]
        axis.add_patch(Rectangle((left, 413), 68.5, 18, fc=palette((score - 50) / .8), ec="#ae6e42", lw=.38))
        label(axis, left + 34, 422, f"{score:.2f}", 9.25, True, "white" if score > 50.62 else "#432411")
    axis.plot([1, 466], [443, 443], lw=.65, color="#b3cac2")
    label(axis, 51, 457, "Separate analyses", 8.6, True, "#174e42")
    for center, name in [(143, "Sensitivity\nand ablation"), (231, "PL, graph and\nPH controls"),
                         (328, "17 records from\n11 studies"), (424, "CALVADOS\ntrajectories")]:
        label(axis, center, 457, name, 8.25, color=DETAIL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results/figures")
    arguments = parser.parse_args()
    output = arguments.output
    output.mkdir(parents=True, exist_ok=True)
    coords, secondary, nodes, edges, scores = load_panel()
    examples = ctd_examples(nodes, edges)
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42, "svg.fonttype": "none",
                         "savefig.bbox": None, "svg.hashsalt": "Q13148-PSL"})
    figure = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    axis = figure.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    axis.set_axis_off()
    input_row(axis, coords, secondary, edges)
    columns(axis, examples)
    summary(axis, scores)
    figure.canvas.draw()
    boxes = [item.get_window_extent() for item in axis.texts]
    assert all(figure.bbox.contains(*point) for box in boxes for point in box.get_points())
    assert not any(box.overlaps(other) for index, box in enumerate(boxes) for other in boxes[:index])
    target = output / "tdp43_original_study_workflow.pdf"
    figure.savefig(target, metadata={"Title": "TDP-43: computational workflow", "Author": "Jiacheng Tian",
                                     "Subject": "WT coordinates: AlphaFold DB AF-Q13148-F1 v6 (CC BY 4.0), rendered here as a ribbon and projection."})
    figure.savefig(output / "Figure_1.svg", metadata={"Date": None})
    figure.savefig(output / "Figure_1.png", dpi=600)
    plt.close(figure)
    print(target, [len(item[1]) for item in examples], scores)


if __name__ == "__main__":
    main()
