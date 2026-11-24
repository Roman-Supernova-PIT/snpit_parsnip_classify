# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

### Changed
- Models are classified by their redshift requirement (`RedshiftRequirement`: `NONE`, `REDSHIFT`, `HOST_PHOTOZ`,
  read from `predict_redshift` and `input_redshift`); only `NONE` (the model predicts its own redshift) is loaded,
  the others are rejected with an `EngineError` naming the requirement. `ModelSettings.predicts_redshift` is replaced
  by `redshift_requirement`.
- Removed the temporary z = 1.0 for models that take the redshift as input (`ASSUMED_REDSHIFT` and its warning).
  `prepare_light_curve` no longer takes `predicts_redshift`.
- `astro-parsnip` comes from the fork `benjaminrose/parsnip` at commit `b6f52f5` (1.4.3 plus the fix for models
  with `input_redshift` false) until PyPI has the fix. PyPI does not accept this dependency, so no release can be
  uploaded meanwhile.
- The default pair for the integration tests is the no-z model `roman_epoch245_noz_zp314_sncosmo_filters.pt` with
  `roman_parsnip_classifier_multiclass.pkl`; the tests check that every redshift is predicted, without warnings.

### Added
- README section "Running in a container": download the pinned model and classifier into a Hugging Face
  cache at image build time, run with `HF_HUB_OFFLINE=1`, and fail the build if a file is missing.
- `redshift_source` in every result (`"predicted"`, or `"input"` for a redshift given to the model) after
  `redshift_error`.
- Integration tests (`pytest -m integration`) with the real model and classifier on the reference light curves: every
  input, the first epoch and a single row of `1004163` give valid results; repeat runs agree; the CLI prints one JSON
  line per input. Skipped unless `SNPIT_PARSNIP_TEST_MODEL`, `SNPIT_PARSNIP_TEST_CLASSIFIER` and
  `SNPIT_PARSNIP_TEST_DATA` name local files.

### Changed
- Flux is no longer rescaled by `zpt`: `flux` and `flux_err` reach ParSNIP unchanged, the scale the models were
  trained on (SNANA `FLUXCAL`). `zpt` is no longer required. `ModelSettings.zeropoint` is removed.
- TEMPORARY: a model that takes the redshift as input gets z = 1.0 for every light curve (`ASSUMED_REDSHIFT`);
  `redshift_final` is ignored. A warning goes to stderr once per batch, and each result lists it under the new
  `warnings` field (empty otherwise).
- `mwebv` is always 0 (no Milky Way correction), whatever the file says, matching how the available model and
  classifier were trained. May change with a new model.

### Added
- Fetchers behind `ArtifactFetcher`: local files, S3 (`S3Fetcher`, downloads to a temporary folder) and Hugging
  Face Hub (`HuggingFaceFetcher`, honours `HF_HUB_CACHE` and `HF_HUB_OFFLINE`); `sha256_of`.
- `ParsnipEngine` behind `ClassifierEngine`: loads the model and classifier once, preprocesses each light curve on its
  own (a light curve ParSNIP rejects fails alone), predicts and classifies the rest in one dataset. Rejects a model
  that needs a host photo-z as input.
- `classify_batch` and `classify`, and the `snpit-parsnip-classify` command (JSON Lines or text on stdout; warnings,
  failures and library output on stderr; exit codes 0, 1, 2). `--model` and `--classifier` are required.
- Pure core: `uris` (local paths, `s3://`, `hf://owner/repo/file[@revision]`), `bands` (Roman band names to the
  `F106` style, match observations to a model's bands), `lightcurve` (validation, per-row zero-point scaling to the
  model's zero point, the metadata ParSNIP reads) and `result` (one result per light curve, JSON line or text).
- `astropy` declared as a runtime dependency (imported directly), with a mypy override (no type information).
- Package skeleton from `snpit_mast_stager`: `src/` layout with the import package `snpit_parsnip` and `py.typed`,
  BSD 3-Clause `LICENSE`, `.gitignore` and `.pre-commit-config.yaml` unchanged, `pyproject.toml` for the PyPI
  distribution `roman_snpit_parsnip` 0.1.0 (Python 3.14), `environment.yml` (`snpit-parsnip-classify`).
- `ci.yml`: the shared workflow on Python 3.14, with CPU-only PyTorch and the wheel checks pointed at the import
  package `snpit_parsnip` (the distribution name differs).
- `release.yml`: on a published GitHub release, build and check the distributions, then upload to TestPyPI and PyPI
  with Trusted Publishing. Not used yet.
