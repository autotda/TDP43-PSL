Supporting numerical data

static_spectral_records.csv contains the 70 retained spectral records.
static_baseline.csv and static_run_scores.csv use terminal effective weight 0.10.
terminal_weight_sensitivity.csv contains uniform-weight, fixed-terminal-resampling,
and single-terminal-omission checks. Its zero-weight rows are sensitivity checks,
not an alternative primary result. terminal_weight_independent_grid.csv contains
the 125 independently varied three-stratum weights.

Run python reproduce_static_summary.py (Python with NumPy) to verify the baseline,
the 5000-resample first-rank frequencies, all uniform-weight point scores, and the
125 complete-input rankings. This check starts from retained spectra; it does not
rerun PETLS eigenvalue calculations or molecular dynamics.

archived_driver_controls.csv and mutation_term_attenuation.csv transcribe retained
major-revision tables. They are not reconstructed from later same-name CSV files.
literature_evidence_by_assay.csv contains 17 variant-study records from 11 studies;
each retains its assay, construct, source locator, DOI, and PMID. No pooled numeric
literature-effect score is supplied.

The dynamic frame files contain saved-frame indices, matched-WT scores, and
self-referenced scores. A saved-frame index is not elapsed time in minutes.
dynamic_summary.csv uses conventional medians from those saved scores. Cutoff and
block-statistic tables preserve the retained analyses. Effects of periodic-boundary
handling have not been recomputed in this package.

simulation_parameters contains saved configuration and residue-parameter files.
Absolute workstation paths in components.yaml have been replaced with basenames.
Original RNA component identifiers are preserved for file compatibility; the RNA
input is a generic r-type 12-mer, not an explicit G/U sequence. RNA configurations
have restart=null; frestart=restart.chk alone does not load a checkpoint. The
configured steps_eq=1000 is inactive because equilibration flags are false.
The sibling trajectories directory holds the DCD files, starting coordinates
and serialized OpenMM systems. The run folders contain no checkpoint binaries.
The repository-level data_checksums.json records SHA-256 hashes of the inputs.
The feature and interval shuffle draws are retained for direct comparison.
The script in this directory is an independent check of the static summary;
the main workflow starts at reproduce.py in the repository root.
