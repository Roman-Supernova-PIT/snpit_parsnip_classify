# snpit_parsnip_classify - Package Scope

## Domain & Purpose
- **Purpose:** classify transients' light curves with ParSNIP: for each, the most probable type, its probability, every type's probability and ParSNIP's redshift, from a single observation upward. A CLI (`snpit-parsnip-classify`, one or many files) and an importable `classify()` / `classify_batch()`. It does not train models or classifiers.
- **Position:** a standalone library and CLI published on PyPI as `roman_snpit_parsnip` and imported as `snpit_parsnip`, also the classification step of the photometry pipeline. It depends on `astro-parsnip` and its trained artifacts only; nothing in the platform. The Lambda that calls it, and its container image, belong to `snpit_phot_aws`.
- **Source of truth:** `design/001_classifier_cli.md` (this folder, `.claude/` of the package repository). Items marked **[OPEN]** there are undecided: ask the user rather than choosing.
- **Repository:** `Roman-Supernova-PIT/snpit_parsnip_classify` (made public before the first PyPI release). Artifacts on Hugging Face at `Roman-Supernova-PIT/snpit-parsnip`. No Read the Docs site.

## Hard Constraints
- **No pipeline logic:** no Lambda handler, no snappl, no queues, no AWS infrastructure. It reads light curves and artifacts by path or URI and returns results.
- **Flux is passed to ParSNIP unchanged** (spec D4): the parquet `flux` is the SNANA `FLUXCAL` scale the models were trained on. `zpt` is ignored and not required.
- **Only models that need no redshift are supported** (spec D7, D9): the engine names each model's redshift requirement (`NONE`, `REDSHIFT`, `HOST_PHOTOZ`) and rejects all but `NONE` at load. The pair is `roman_epoch245_noz_zp314_sncosmo_filters.pt` with `roman_parsnip_classifier_multiclass.pkl` (spec D18). Redshift input is a later, additive feature (an optional argument of `classify_batch`); each result carries `redshift_source` (spec D16).
- **`mwebv` is always 0** (spec D25): the model and classifier were trained without a Milky Way correction.
- **astro-parsnip comes from the fork `benjaminrose/parsnip`** at a pinned commit (spec D26) until PyPI has the fix for models with `input_redshift` false. No PyPI release while this holds (**[OPEN]**).
- **Labels are ParSNIP's own** (spec D8), never renamed.
- **No minimum number of observations** (spec D22); only a light curve with no positive flux is rejected.
- **Artifacts are trusted code** (spec D11): only the defaults pinned to a commit, or locations the user controls.
- **Tests use fakes and moto,** never AWS, Hugging Face or a real model, except the marked slow integration tests (spec section 10).
- **Publishing is done by a person:** PyPI trusted publishers, GitHub releases and Hugging Face uploads (spec sections 5 and 9).

## Exceptions to the Workspace Rules
- **Docstrings are numpy-style** (spec D3; overrides Rule 6 for this package only). Keep them accurate and short.
- **Python 3.14** (spec D2).
- **An extra workflow** `release.yml` for PyPI (spec section 9).

## Code & Build Notes
- Scaffold from `snpit_mast_stager`. Pure modules (`uris`, `bands`, `lightcurve`, `result`); I/O behind ABCs (`ArtifactFetcher`, `ClassifierEngine`).
- No default artifacts until they are published on Hugging Face: `--model` and `--classifier` are required (spec D23).
- `sncosmo` and `extinction` build from source on Python 3.14 (no wheels; spec D24): a C compiler is needed.
- Runtime dependencies: `astro-parsnip` (the fork of spec D26), `astropy`, `boto3`, `huggingface_hub`, `pandas`, `pyarrow`, and the versions the classifier pickle needs: `scikit-learn ~=1.9`, `lightgbm >=4,<5`, `numpy >=2` (spec D10). Add nothing else without approval.
- Artifacts: pinned `hf://` defaults or a local path; a container carries the Hugging Face cache with `HF_HUB_OFFLINE=1` (spec section 5). The package reads no environment variable itself.
- Observations in bands the model lacks are dropped with a warning, never an error (spec D13). stdout carries only results, as JSON Lines (spec D14, section 4.4). In a batch, a failed file is reported on stderr and set aside; the exit code is 1.

## Environment & Commands
- Conda env `snpit-parsnip-classify` (Python 3.14): `conda activate snpit-parsnip-classify`; `pip install -e ".[dev]"`; `pytest -v tests/` (integration tests skip unless `SNPIT_PARSNIP_TEST_MODEL`, `SNPIT_PARSNIP_TEST_CLASSIFIER` and `SNPIT_PARSNIP_TEST_DATA` are set; run them with `pytest -m integration`); `ruff check src/ tests/`; `ruff format src/ tests/`; `mypy`.
- Distribution check: `python -m build` then `twine check dist/*`.
