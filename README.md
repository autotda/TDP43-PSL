# Persistent sheaf Laplacian analysis of TDP-43 variants

Code and input data for *Persistent Sheaf Laplacian–Based Topological Spectral Modeling of Aberrant Maturation in Pathogenic TDP-43 Variants* (Jiacheng Tian).

The original code and its documentation are released under the [MIT License](LICENSE). Data and third-party materials retain their [source terms and attribution](DATA_SOURCES.md). [中文说明](README.zh-CN.md)

The five constructs are WT, M337V, A315T, Q331K and Q343R. The static panel uses human TARDBP (UniProt Q13148), full-length residues 1–414 and CTD/LCD residues 267–414. The score is a WT-referenced summary of spectral differences, not a calibrated biological effect size.

[![Figure 1. TDP-43 annotations, the M337V graph, CTD filtration, persistent sheaf Laplacian spectra and static scores.](figures/Figure_1.png)](figures/Figure_1.pdf)

**Figure 1. Computational workflow.** The M337V example follows residues 267–414 through three filtration thresholds. The matrices show the block for residues 331–343; the histograms show the full CTD spectra. Each static score combines the full-length and CTD analyses. [View the manuscript figure as a PDF](figures/Figure_1.pdf).

## Quick start

Use **64-bit CPython 3.11**. From the repository root, create a new environment. Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe reproduce.py
```

Linux:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python reproduce.py
```

All remaining commands use `python` from the chosen environment. The default run requires NumPy and PyYAML only. It uses local snapshots, reads the DCD files and recomputes the statistics. It does **not** solve new spectra or integrate MD. No network requests are made by the analysis.

Check `results/verified.json` for `"status": "passed"`. A failed comparison raises an error. Each run replaces the outputs for that analysis. Use separate working copies for concurrent runs. Do not use Python optimization flags. [中文说明](README.zh-CN.md) · [Data attribution](DATA_SOURCES.md) · [Tested scope](verification/README.md)

## What is recalculated?

| Starting point | Calculation | Output under results/ |
|---|---|---|
| Database snapshots | Rebuild annotation and mutation tables, structure and conformer manifests, then compare every node and edge with the frozen panel | processed/ |
| 280 sets of eigenvalues | Derive extrema and nullities, interval summaries, WT shifts, method ranks and 5,000 paired bootstrap samples | interval_metrics.csv, scores_and_ranks.csv, paired_gap_comparisons.csv |
| Interval metrics | Omit one unit or one component, test equal/PCA/single and 5,000 Dirichlet weights; vary the terminal weights | interval_omission.csv, component_omission.csv, weight_summary.json, terminal_grid.csv |
| Mutant spectra and archived feature shuffles | Reassign labels within intervals; enumerate 24 intact-profile exchanges; summarize the 50 archived feature shuffles | nulls.csv, verified.json |
| 8 DCDs, per-frame interval summaries | Check DCD layout, counts, coordinates and central chain of each frame. Recalculate matched-WT and self-referenced scores, block statistics and five cutoff summaries | dynamic_summary.csv, cutoffs.csv, A315T_condition_statistics.csv |

The primary score uses positive widths and an **effective terminal weight of 0.10** for retained zero-width records. The component weights are 0.35, 0.25, 0.20 and 0.20, renormalized over available components. Full-length degree 0 and CTD degrees 0 and 1 define three resampling strata. The two regional raw scores are averaged before mapping to 0–100. A zero terminal weight is a sensitivity test only. The threshold-perturbation branch re-bins rounded edge scores; its reference value of 50.7269 is not the primary score.

The reference M337V score is **50.77525027**, with first-rank frequency **0.8884** (5,000 interval resamples, seed 20260324). The standard PL and edge-weighted PL frequencies are 0.0458 and 0.0218. Both paired 95% intervals for the improvement in the leading margin include zero. Removing the mutation term puts M337V third. The one-sided intact-label result is 6/24; shuffling separately within intervals answers a different question.

## Native spectral calculations

`environment.txt` installs all Python dependencies for analysis, plotting, OpenMM and the Windows build helper. It includes the PETLS wheel on Linux x86-64. For individual workflows use `requirements-native.txt`, `requirements-md.txt`, `requirements-figure.txt` or `requirements-build.txt` as appropriate. The Windows PETLS extension must be built separately. No local binary or machine-specific path is shipped.

- **Linux x86-64**: use `python -m pip install -r environment.txt` in a CPython 3.11 environment. A wheel is published for PETLS 1.0.1; this platform was not tested here.
- **Windows x64**: see [the compiler setup](tools/WINDOWS.md) after installing `environment.txt`. The ordinary quick start does not require a compiler.
- PETLS is a native floating-point solver. A different compiler or CPU can change small eigenvalues. Checks are deliberately strict. The raw recalculation is saved in `results/native_spectra.json` before comparison. No alternative eigensolver or fallback to reference scores is used on failure.

```sh
python reproduce.py --native
python reproduce.py --extended
python reproduce.py --feature-shuffles 50 --workers 4
python reproduce.py --dcd-frames 425 --workers 4
python reproduce.py --figure
```

- `--native` computes labeled PSL, standard PL, edge-weighted PL and a unit-restriction cross-check directly on the regenerated graph. It also computes the graph-Laplacian and PH-proxy comparators.
- `--extended` includes native solving, removal of five edge channels and six feature groups, five mutation-prior levels and five filtration/amplitude settings. Edge removal excludes each edge carrying the named channel, including overlapping channels. The feature tests hold topology fixed.
- `--feature-shuffles N` regenerates N of 50 shuffles using seed 20260507 plus the zero-based replicate number. The remaining rows come from the archived draws. Set N to 50 to regenerate the entire null.
- `--dcd-frames N` recomputes the first N frames of each trajectory, comparing selected chains, edge counts and interval spectra with the archive. It uses archived summaries only for remaining frames and the separate cutoff tests. Use 1 for a smoke test, or 425 for all 1,730 frames. `--workers` is 1 by default; more workers use more memory.
- `--figure` renders the computational workflow using the deposited model and panel, with the recorded spectral data. It is not a script for all manuscript graphics.

Flags may be combined. To rerun all static and coordinate checks without a new simulation:

```sh
python reproduce.py --extended --feature-shuffles 50 --dcd-frames 425 --workers 4 --md-steps 0
```

## Optional MD

MD is **off by default**. The archive contains the actual OpenMM 8.2 XML systems produced by CALVADOS, starting PDBs, parameter records, and DCD frames. There is no need to generate new trajectories to analyze the published data.

```sh
python -m pip install -r requirements-md.txt
python reproduce.py --md-only --md-case A315T_CTD_LCD_protein_only_cpu_probe100k --md-steps 2
```

Choose an exact directory name from `data/trajectories/`. A positive step count enables minimization followed by that many steps for one system. The upper limit is the original production count in its YAML file. The CPU integrator is LangevinMiddle, 0.01 ps per step. A run shorter than the production stride writes one frame at its end. Outputs are isolated under `results/md/` and never used to replace the study trajectories. This path starts from saved systems rather than rebuilding the force field or resuming a binary checkpoint. New stochastic trajectories need not be bitwise identical to the archived ones.

The long-run M337V comparison ends at 72.25 (protein only) and 36.98 (RNA containing). The final 100-frame means are 59.7306 and 54.7668. These comparisons use one trajectory per construct and condition. Box size and concentration also differ. The A315T series have 20 saved frames per trajectory. No frame is an independent biological replicate.

## Repository layout

- `data/raw/`: source snapshots; `data/frozen/`: exact graph checks. The PhaSePro input is a compact annotation table in `data/reference/phasepro_annotations.json`, not the full database entry.
- `data/reference/`: numerical reference tables, native spectra, shuffle draws, simulation parameters and 17 curated records from 11 studies.
- `data/trajectories/`: all eight matched runs; `data/dynamic/`: interval tables for baseline, short probe and cutoff analyses.
- `scripts/`: offline extraction, graph construction, PETLS and analysis modules, DCD projection, OpenMM integration and workflow plotting.
- `data_checksums.json`: SHA-256 of the packaged inputs. Preserve `.gitattributes` so Git does not convert data line endings.
- `verification/`: selected outputs of local test runs. The analysis reads the inputs and reference data, not the verification reports.
