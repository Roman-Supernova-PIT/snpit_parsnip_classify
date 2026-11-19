# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

### Added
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
