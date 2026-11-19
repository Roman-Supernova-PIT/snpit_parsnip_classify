# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

### Added
- Package skeleton from `snpit_mast_stager`: `src/` layout with the import package `snpit_parsnip` and `py.typed`,
  BSD 3-Clause `LICENSE`, `.gitignore` and `.pre-commit-config.yaml` unchanged, `pyproject.toml` for the PyPI
  distribution `roman_snpit_parsnip` 0.1.0 (Python 3.14), `environment.yml` (`snpit-parsnip-classify`).
- `ci.yml`: the shared workflow on Python 3.14, with CPU-only PyTorch and the wheel checks pointed at the import
  package `snpit_parsnip` (the distribution name differs).
- `release.yml`: on a published GitHub release, build and check the distributions, then upload to TestPyPI and PyPI
  with Trusted Publishing. Not used yet.
