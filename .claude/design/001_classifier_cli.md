# Design Spec 001: ParSNIP Light-Curve Classifier (`snpit_parsnip_classify`)

**Status:** Draft 9 (2026-11-24). Draft 6 approved by the user 2026-11-18; draft 7 adds the user's decisions of
2026-11-19: no default artifacts until they are published (D23), and `sncosmo` and `extinction` built from source on
Python 3.14 (D24). Draft 8 records the user's decisions of 2026-11-19 after build step 3: flux unscaled (D4), a
temporary z = 1 (D7), the interim model (D9), `mwebv` = 0 (D25); and the move of this spec into the package repository
(D1, 2026-11-24). Draft 9 records the user's decisions of 2026-11-24: the no-z model
`roman_epoch245_noz_zp314` with its multiclass classifier (D9, D18), `mwebv` = 0 confirmed for it (D25), and
astro-parsnip from a patched fork (D10, D26); the redshift requirement of a model and the output's
`redshift_source` (D7, D16). The PyPI consequence of D26 is **[OPEN]**. Build steps 1 to 4
are merged. Items marked **[OPEN]** are undecided: ask
the user rather than choosing.
**Author:** Roman Supernova Project Infrastructure Team
**Target Module:** repository `Roman-Supernova-PIT/snpit_parsnip_classify`, import package `snpit_parsnip`, PyPI
distribution `roman_snpit_parsnip`
**Depends on:** `astro-parsnip` (PyPI), the trained artifacts (section 5). Nothing in the platform.

---

# 1. Overview

The classification step of the photometry pipeline: it takes one or more transients' multi-band light curves, from a
single observation upward, and returns, for each, the transient type that ParSNIP finds most probable, that probability,
the probabilities of every type and ParSNIP's redshift.

```
light curves (.parquet, local or s3://) --> normalize (bands; flux unchanged, D4) --> ParSNIP model
   (latent features, redshift) --> ParSNIP classifier --> one result per light curve
```

ParSNIP classifies in **two stages, with two trained artifacts**:

1. The **ParSNIP model** (a PyTorch `.pt`, loaded with `parsnip.load_model`; an encoder and a decoder) encodes a light
   curve into latent features (`color`, `s1..s3`, `luminosity`, ... with their errors) and, for the default model, a
   redshift.
2. The **classifier** (`parsnip.Classifier`, an ensemble of LightGBM models saved with `Classifier.write`) turns those
   features into class probabilities, averaged over its folds.

A classifier fits only the model whose features it was trained on; both defaults are supplied by the user (sections 6
and 7).

**This package is a standalone library and CLI**, published on PyPI, not a Lambda package: it runs on a laptop, on HPC
and inside a Lambda container. It holds no handler, no AWS infrastructure and no pipeline logic. The Lambda that calls
it, and its container image, belong to `snpit_phot_aws` (section 8).

**In scope:** the classification CLI and library, batch input, reading local and `s3://` inputs, fetching the artifacts,
the tests, the examples, the PyPI release. **Out of scope:** training the ParSNIP model or the classifier, the Lambda
handler and the container image, the light-curve assembly upstream (section 8).

---

# 2. Decisions

| # | Decision | Source |
|---|---|---|
| D1 | **Standalone package** in the `Roman-Supernova-PIT` organization. Its design (this spec, `PACKAGE_SCOPE.md`, `LOG.md`) lives in the package repository under `.claude/` (moved from `snpit_pipeline_design` on 2026-11-24 by the user: these are designs for this analysis package, not for the pipeline). Whether `snpit_pipeline_design` keeps listing it in `repos.txt` and its README is for its owners. Scaffold copied from `snpit_mast_stager` (pyproject, ruff, mypy, pre-commit, `.gitignore`, `LICENSE`, `ci.yml`, pointer `CLAUDE.md`), with the differences below. | User, 2026-11-17 |
| D2 | **Python 3.14** (`requires-python = ">=3.14"`). The Lambda `python:3.14` base image exists (AWS, 2025-11). PyPI has 3.14 wheels for `torch`, `lightgbm`, `scikit-learn` and `numpy` (checked 2026-11-18); `astro-parsnip` and `lcdata` are pure Python; `sncosmo` and `extinction` have none (D24). | User (build prompt) |
| D3 | **numpy-style docstrings**, overriding workspace Rule 6 for this package only: it is published for users outside the pipeline, who read the docstrings as the API reference. | User, 2026-11-17 |
| D4 | **Flux is passed to ParSNIP unchanged; `zpt` is ignored.** Replaces the 2026-11-18 rule (scale each row by `10**(0.4 * (25 - zpt))`). The parquet `flux` equals the SNANA `FLUXCAL` the models were trained on: features from unscaled flux match `roman_sundial_predictions_full.csv` to 1e-4, and deep and wide visits of 2344746 agree only unscaled. `zpt` is each exposure's instrumental zero point (it tracks `sky_rms`). Scaling by it gives wrong redshifts with the no-z model and TDE/iax for all five reference SNe Ia with epoch350. The 2026-11-18 magnitude argument (about 22 mag for 1004163 if read as FLUXCAL) is unresolved, but does not change what the models expect. `zpt` is no longer required. | User, 2026-11-19 |
| D5 | **Artifacts come from a public Hugging Face repository, or from a local path.** Once the artifacts are published, the package-level defaults are `hf://` URIs pinned to a full commit hash; until then there are no defaults (D23). The same defaults work inside a container with no network: the image carries the Hugging Face cache and sets `HF_HUB_OFFLINE=1` (section 5). An explicit local path or `s3://` URI is also accepted. | User, 2026-11-18 |
| D6 | **Band names are normalized to the `F106` style** whatever the input uses: `Y106`, `Y106-Y`, `f106`, `roman::f106` and `F106` all become `F106` (rule in section 4.1). The model's own band list is normalized the same way to match each observation to the model. | User, 2026-11-17 |
| D7 | **A model's redshift requirement is named, and only models that need none are supported for now.** From its settings, a model is one of `NONE` (`predict_redshift` true, `input_redshift` false: predicts its own redshift), `REDSHIFT` (`predict_redshift` false, whatever `input_redshift`: ParSNIP reads the redshift from each light curve) or `HOST_PHOTOZ` (both true: needs a host photometric redshift and its error as encoder inputs, and predicts the redshift). The engine reads it at load and rejects `REDSHIFT` and `HOST_PHOTOZ` with an `EngineError` naming the requirement (exit code 1); `redshift_final` is ignored. All redshift metadata sent to ParSNIP is set in one place (`lightcurve.py`). **Later, additive:** an optional `redshifts` argument of `classify_batch` (per input, a value and an optional error), which the caller resolves from wherever the redshift lives, and a matching CLI option; the requirement it serves is then no longer rejected, and an input without a redshift fails alone (D17). Every published model and classifier pair records its requirement and the redshift source it was trained with (section 5). Replaces the temporary z = 1.0 of 2026-11-19 (`ASSUMED_REDSHIFT` and its warning are removed). | User, 2026-11-24 |
| D8 | **Labels are the classifier's own** (`Classifier.class_names`), never renamed. For the default classifier: `91bg`, `CCSN`, `KN`, `SLSN`, `SN1a`, `TDE`, `iax`, `ilot`, `pisn` (section 6). The README lists them. | User (build prompt) |
| D9 | **Default model: `roman_epoch245_noz_zp314_sncosmo_filters.pt`** (section 7), from the trainer's repository `Roman_Earlylc_Classifications` (`using_parsnip/`, commit `e217dcd`). It predicts its own redshift, is already in the format `parsnip.load_model` reads, with sncosmo band names; no conversion. Replaces `roman_epoch250_noz_sncosmo_filters.pt` (2026-11-18, never given a classifier) and the interim `roman_epoch350` at z = 1 (2026-11-19). | User, 2026-11-24 |
| D10 | **Runtime dependencies:** `astro-parsnip` (for now from the fork of D26), `astropy` (imported directly to read and build tables; added 2026-11-19 by the user), `boto3`, `huggingface_hub`, `pandas` and `pyarrow` (astropy 8's Parquet reader requires both and nothing else installs them; added 2026-11-19 by the user), and the libraries the classifier pickle needs at the versions it was saved with: `scikit-learn ~=1.9`, `lightgbm >=4,<5`, `numpy >=2` (section 6). A pickle of their objects may not load under other versions. **[OPEN]** the exact LightGBM minor version (the pickle records only its model format `v4`). | Proposed |
| D11 | **Pickled artifacts are trusted code.** `parsnip.load_model` calls `torch.load(weights_only=False)` and `Classifier.load` calls `pickle.load`: loading either runs whatever the file contains. The README says so; the defaults are pinned to a commit of the project's own repository. | Proposed |
| D12 | **One object per input file.** A result's `object_id` is the metadata `name`, else the file stem. | Proposed |
| D13 | **Observations in bands the model does not know are dropped with a warning** on stderr naming the bands and the number of rows; never an error. A light curve with no observation left in the model's bands is an error for that file (nothing to classify). With the default model, `F213` and `F146` are dropped. | User, 2026-11-18 |
| D14 | **stdout carries only results.** parsnip and LightGBM print to stdout; the CLI redirects their output to stderr while loading and predicting, so the JSON can be piped to `jq`. | Proposed |
| D15 | **Provenance in each result:** the model and classifier as given (URI or path) and the SHA-256 of each file as loaded. | User, 2026-11-18 |
| D16 | **Redshift in each result:** ParSNIP's `predicted_redshift` and `predicted_redshift_error`, and `redshift_source`: `"predicted"` (by ParSNIP, also for a `HOST_PHOTOZ` model) or `"input"` (the value given to a `REDSHIFT` model, with `null` for the error). Only `"predicted"` occurs until D7's redshift input exists; the field and the nullable error are in the contract now so that consumers handle them before they vary. The error is ParSNIP's own and is much smaller than the actual scatter: 0.008 to 0.010 against offsets up to 0.10 on the five reference SNe Ia (2026-11-24). | User, 2026-11-18 |
| D17 | **Batch input:** the CLI takes one or more light-curve files; the library has `classify_batch`. The model and classifier are loaded once and ParSNIP predicts all light curves in one dataset (section 4.2). A file that fails is reported and set aside, the others are still classified (section 4.3). | User, 2026-11-18 |
| D18 | **Default classifier: `roman_parsnip_classifier_multiclass.pkl`** from the same commit as the model of D9 (section 6), keeping the labels of D8. The binary `roman_parsnip_classifier_1aonly.pkl` (`SN1a`, `Other`) is not used. The package does not train classifiers. Replaces `roman_parsnip_classifier.pkl` (trained on `roman_epoch350`). | User, 2026-11-24 |
| D19 | **License: BSD 3-Clause**, the scaffold's `LICENSE` copied byte for byte (copyright "Roman Supernova Project Infrastructure Team"), as the workspace rule requires. | User, 2026-11-18 |
| D20 | **Published on PyPI as `roman_snpit_parsnip`** (normalized `roman-snpit-parsnip`; free on PyPI on 2026-11-18), **imported as `snpit_parsnip`**. The repository is made public before the first release. Release process in section 9. | User, 2026-11-18 |
| D21 | **Hugging Face repository `Roman-Supernova-PIT/snpit-parsnip`** for the model, its classifier and the model card (section 5). | User, 2026-11-18 |
| D22 | **A single observation is enough.** The package sets no minimum number of observations, epochs or bands; one row in a model band can be classified. ParSNIP itself accepts one observation (it needs at least one row in a model band and the time window). The one case it cannot handle is a light curve whose brightest flux is not positive: ParSNIP divides every flux by that peak, so the result would be meaningless; such a file fails with a clear reason instead (section 3). Each result reports `n_observations` and `n_bands` so a caller can judge how much data stood behind it. | User, 2026-11-18 |
| D23 | **No default artifacts until they are published.** Nothing is on Hugging Face yet, so there is no commit to pin. Until then `--model` and `--classifier` are required CLI arguments, and `model_path` and `classifier_path` are required arguments of `classify` and `classify_batch`. `HuggingFaceFetcher` is built and unit-tested against a fake download function (section 10), with no live Hugging Face test. When the artifacts are published, the pinned defaults are added (build step 5); a required argument becoming optional breaks no caller. | User, 2026-11-19 |
| D24 | **`sncosmo` and `extinction` are installed by pip from source on Python 3.14.** Neither has a CPython 3.14 wheel on PyPI (checked 2026-11-18: `sncosmo` 2.13.1 has no 3.14 wheel and no Linux wheel at all; `extinction` 0.4.10 has only free-threaded `cp314t` wheels), so pip compiles them, which needs a C compiler. `environment.yml` stays free of dependencies, as the workspace rule requires; conda-forge builds were considered and not chosen. The user asks the `sncosmo` developers for a 3.14 wheel before the AWS deployment; if none exists then, the Lambda image needs a compiler in a build stage (section 8). The README states the compiler requirement. | User, 2026-11-19 |
| D25 | **No Milky Way extinction correction: `mwebv` = 0 for every light curve**, whatever the file's `mwebv`. `roman_epoch350` and its classifier were trained with `mwebv` = 0; the file's value moves the features by 3e-3 to 1e-2. Confirmed for the no-z pair of D9 and D18 (trained on unscaled `FLUXCAL` with `mwebv` = 0). | User, 2026-11-19; confirmed 2026-11-24 |
| D26 | **astro-parsnip from a patched fork until PyPI has the fix.** astro-parsnip 1.4.3 (the latest on PyPI, and LSSTDESC/parsnip `main` on 2026-11-24) raises `UnboundLocalError` in `ParsnipModel._get_data` for every model with `input_redshift` false, so it cannot run the model of D9. The fork `benjaminrose/parsnip`, branch `fix-extra-input-data`, is upstream `main` (1.4.3 plus CI files) with one line added (`extra_input_data = []`); the dependency is `astro-parsnip @ git+https://github.com/benjaminrose/parsnip.git@<full commit hash>`. Back to the PyPI release once upstream ships the fix. **[OPEN]** PyPI rejects an upload whose dependencies use a direct URL, so no PyPI release (section 9) is possible while D26 holds. | User, 2026-11-24 |

---

# 3. Input Contract

A Parquet file that `astropy.table.Table.read` reads with its metadata (the format of
`parsnip-ref/1004163.parquet`), one object per file.

* **Required columns:** `mjd` (float), `band` (string, any style of D6), `flux`, `flux_err` (float), passed on unchanged (D4).
  Other columns (`zpt`, `NEA`, `sky_rms`, ...) are ignored.
* **Optional metadata:** `name` (object id, D12). `mwebv` is ignored (always 0, D25) and `redshift_final` is ignored
  (D7).
* **Rejected with an error for that file:** a missing required column, an empty table, a non-finite `mjd`, a
  band that D6 cannot read, no row left in the model's bands (D13), no row with a positive flux (D22).
  Rows with a non-finite `flux` or `flux_err` are dropped with a warning.
* **Metadata sent to ParSNIP:** `object_id`, `mwebv` = 0 for every light curve (D25; every light curve of a
  batch must carry the same keys because lcdata stacks them into one table), and the redshift keys (D7, a `NONE` model): `redshift` and the host keys `hostgal_specz`, `hostgal_photoz`, `hostgal_photoz_err` are set to NaN:
  parsnip 1.4.3 reads the host keys for every such model (a `KeyError` without them) but uses them only in its training
  loss, or as an encoder input when `input_redshift` is also true, a combination this package rejects (D7).

---

# 4. Package Design

Functional core, imperative shell (Rule 8); each I/O class behind an `ABC` (not `Protocol`); no I/O in constructors.

```
src/snpit_parsnip/
├── __init__.py        # __version__; re-exports classify, classify_batch (default URIs added at build step 5, D23)
├── uris.py            # pure: parse local / s3:// / hf:// locations
├── bands.py           # pure: normalize_band(), split observations into model bands and dropped bands
├── lightcurve.py      # pure: input table -> ParSNIP light curve (columns, metadata, validation)
├── result.py          # pure: one prediction row + probabilities -> result dict; to_json_line(), to_text()
├── fetch.py           # I/O: ArtifactFetcher ABC; LocalFetcher, S3Fetcher, HuggingFaceFetcher; sha256_of()
├── engine.py          # I/O: ClassifierEngine ABC; ParsnipEngine (load model + classifier, predict, classify)
├── classify.py        # classify(), classify_batch()
├── cli.py             # snpit-parsnip-classify: argparse, main() -> exit code
└── py.typed
```

## 4.1 Band normalization (`bands.py`)

Strip, drop a `roman::` prefix and a `-X` suffix, upper-case, then replace the leading letter of a known Roman filter
by `F`: `R062, Z087, Y106, J129, H158, F184, K213, W146` → `F062, F087, F106, F129, F158, F184, F213, F146`. A name
that is not a Roman filter is an error. String methods only (Rule 10). The model's bands (`f062` ... `f184` for the
default) go through the same function, and each observation is sent to ParSNIP under the model's own spelling.

## 4.2 Flux (`lightcurve.py`)

No scaling (D4): `flux` and `flux_err` become ParSNIP's `flux` and `fluxerr` unchanged. A test pins this for rows with
different `zpt`.

## 4.3 `classify` and `classify_batch`

```python
def classify_batch(
    light_curve_paths: list[str],
    model_path: str,
    classifier_path: str,
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]: ...  # (results, [(path, error message)])


def classify(
    light_curve_path: str,
    model_path: str,
    classifier_path: str,
) -> dict[str, Any]: ...  # one result; raises on failure
```

`classify_batch` reads like an outline: fetch and hash the two artifacts, load the engine once, read and normalize
every light curve (a file that fails goes to the failures list with its reason), predict all valid light curves in one
`lcdata` dataset, classify them, build one result per light curve in input order. `classify` calls it with one path
and raises the failure as an exception. The build prompt's `classify(light_curve_path, model_path)` also needs the
classifier until the defaults exist (D23).

For a Lambda, loading the model once per container matters more than one call's speed, so `ParsnipEngine` is also
usable on its own: the Lambda builds it once at init and calls it per event (section 8). `parsnip.load_model` treats a
path without a `.` as the name of a built-in model, so the engine passes the fetched file's full path and checks that it
ends in `.pt`.

## 4.4 CLI: `snpit-parsnip-classify`

| Argument | Meaning | Default |
|---|---|---|
| `inputs` | One or more light curves, local paths or `s3://` URIs (a shell glob works) | required |
| `--model`, `-m` | ParSNIP model, local / `s3://` / `hf://` | required until build step 5 (D23) |
| `--classifier`, `-c` | ParSNIP classifier, same schemes | required until build step 5 (D23) |
| `--output-format` | `json` (JSON Lines) or `text` | `json` |
| `--version` | print the package version | |

* **stdout:** one result per successfully classified input, in input order. `json` writes JSON Lines (one JSON object
  per line), so a single input prints exactly one object and a batch can be streamed into `jq` or pandas. `text` writes
  one block per input, separated by a blank line.
* **stderr:** warnings (dropped rows and bands), one line per failed input with its reason, and parsnip's and
  LightGBM's own output (D14).
* **Exit code:** 0 if every input was classified; 1 if any input failed (the others are still on stdout) or an artifact
  could not be loaded; 2 on a usage error (argparse).

## 4.5 Output (one per light curve)

```json
{
  "input": "<the input as given>",
  "object_id": "<D12>",
  "model": "<model URI or path as given>",
  "model_sha256": "<hex>",
  "classifier": "<classifier URI or path as given>",
  "classifier_sha256": "<hex>",
  "n_observations": 1,
  "n_bands": 1,
  "redshift": 0.0,
  "redshift_error": 0.0,
  "redshift_source": "predicted",
  "classification": "<label with the highest probability>",
  "probability": 0.0,
  "all_probabilities": {"<label>": 0.0},
  "warnings": ["<caveats for this result; empty if none>"]
}
```

A non-finite probability or redshift fails that input rather than writing invalid JSON (`NaN`).
`n_observations` and `n_bands` count the rows and bands that reached ParSNIP (after D13 and the dropped non-finite
rows). The SHA-256 is of the file actually loaded (after fetching), computed once per batch. `text` prints one
`key: value` line per field, then one indented line per label, then the warnings (`warnings: none` when empty). Ties in the highest probability take the first label in
the classifier's order.

---

# 5. Distributing the Artifacts (D5)

There is no single industry standard. Hugging Face Hub (a pinned commit, a local cache) is the common choice for ML
libraries; scientific Python packages often use `pooch` with Zenodo and a SHA-256 registry; in-house AWS services read
`s3://` at init. Hugging Face is chosen because the package must work for users outside the pipeline, who cannot read
the per-stage pipeline bucket.

* **Repository:** the public Hugging Face model repository `Roman-Supernova-PIT/snpit-parsnip` (D21), holding the
  model, its classifier, and a model card (training set, the model the classifier was trained on, the flux zero point of the training set, the redshift requirement and redshift source (D7), `mwebv`, labels,
  library versions, the SHA-256 of each file). Named
  after the package rather than one model, because new models are new files and commits in the same repository. File
  names carry the model's identity so a model and its classifier pair by name:
  `roman_epoch245_noz_zp314_sncosmo_filters.pt` and `roman_epoch245_noz_zp314_sncosmo_filters_classifier.pkl` (the
  supplied `roman_parsnip_classifier_multiclass.pkl`, renamed on upload). Each published pair also gets a git tag on Hugging Face (`v<package version>`) for people; the package still
  pins the full commit hash. **[OPEN]** the license of the artifacts.
* **Defaults (added at build step 5, D23):** `hf://Roman-Supernova-PIT/snpit-parsnip/<file>@<full commit hash>` for
  the model and the classifier, both from the same commit. A commit's files never change, so the commit is the version.
* **Fetching:** `HuggingFaceFetcher` calls `hf_hub_download(repo_id, filename, revision=<commit>)` and returns the
  cached local path. It honours Hugging Face's own variables (`HF_HUB_CACHE`, `HF_HUB_OFFLINE`); the package reads no
  environment variable itself.
* **Inside a container (no network):** the image runs `hf download <repo> --revision <commit>` at build time into a
  cache folder in the image and sets `HF_HUB_CACHE` to it and `HF_HUB_OFFLINE=1`. `hf_hub_download` then returns the
  file from the image without any HTTP call and fails clearly if it is missing. The defaults stay the same everywhere,
  and the image tag pins code and model together. A plain local path (`--model /opt/model/x.pt`) works as well.
* **Releasing a new model or classifier:** push it to the Hugging Face repository, then change the pinned commit in the
  package and release the package (CHANGELOG entry).

Packaging the artifacts inside the wheel was ruled out: the shared pre-commit hook `check-added-large-files` rejects
files over its limit, and every model update would need a larger package release.

---

# 6. The Default Classifier (checked 2026-11-24)

`Roman_Earlylc_Classifications/using_parsnip/roman_parsnip_classifier_multiclass.pkl` (3.5 MB, SHA-256
`d8cd5758e4a8d1e6d81ac350d8b99a71281bd8e908cc843d3dcf7c51d0a6d8cc`), from the trainer's commit `e217dcd`. Read first
without running its pickle (a restricted unpickler that imports nothing), then loaded with `Classifier.load`.

| Property | Value |
|---|---|
| Object | `parsnip.classifier.Classifier`, 10 folds of `lightgbm.sklearn.LGBMClassifier` (multiclass, 100 trees, `min_child_weight` 1000) |
| Classes (D8) | `91bg`, `CCSN`, `KN`, `SLSN`, `SN1a`, `TDE`, `iax`, `ilot`, `pisn` |
| Features | `color`, `s1`, `s2`, `s3`, `luminosity` and their errors, `reference_time_error` (11) |
| Saved with | scikit-learn 1.9.0, LightGBM model format v4, numpy 2 (D10) |
| Imports when loaded | only `parsnip`, `lightgbm`, `sklearn` and `numpy` classes |

Trained on the predictions of the model of section 7, from unscaled `FLUXCAL` with `mwebv` = 0 (confirmed by the user,
2026-11-24). On the five SNe Ia of `parsnip-ref` all are classified SN1a (0.64 to 0.95), with predicted redshifts
within 0.10 of the truth; on the trainer's `1019518.parquet` it gives the same result as the trainer's notebook. A
classifier for another model, or trained on another flux scale, would load and run and be silently wrong, so any
replacement pair is published together with the same two facts in the model card (section 5).

**Known limit:** with one or a few observations (D22), the features lie far from those of full simulated light curves,
and the probabilities are an extrapolation. `n_observations` and `n_bands` in each result let a caller weigh them.

---

# 7. The Default Model (checked 2026-11-24)

`Roman_Earlylc_Classifications/using_parsnip/roman_epoch245_noz_zp314_sncosmo_filters.pt` (4.76 MB, SHA-256
`9d31dbb78f24af8feaa9e2484a8efb5f75a51ca912ee6fb62c4c259ea3e5695e`). Its weights differ from every earlier model (a new
training run). It loads with `parsnip.load_model` and runs only with the parsnip fix of D26.

| Setting | Value | Meaning here |
|---|---|---|
| format | `(settings, state_dict)` tuple, 50 tensors | what `parsnip.load_model` expects; no conversion (D9) |
| `predict_redshift` / `input_redshift` | `True` / `False` | predicts its own redshift; needs none (D7, D16) |
| `bands` | `f062, f087, f106, f129, f158, f184` | sncosmo built-in names; `F213` and `F146` are dropped (D13) |
| `zeropoint` | `31.4` | used by ParSNIP only to compute the `luminosity` feature (a constant offset); the input flux is not scaled (D4) |
| `band_mw_extinctions` | non-zero | the Milky Way correction scales with `mwebv`, which is 0 (D25) |
| `max_redshift` | `3.1` | upper end of the predicted redshift |
| `time_window` / `time_pad` | `300` / `100` | grid points kept around the reference time; observations outside are cut by ParSNIP |
| `model_version` | `2` | current for parsnip 1.4.3 |

---

# 8. Running in AWS Lambda (built later in `snpit_phot_aws`)

This package builds no image; this section states what the Lambda in `snpit_phot_aws` will need.

* **A container image, not a zip.** PyTorch (CPU) alone exceeds the 250 MB unzipped limit of zip functions and layers;
  a container image may be up to 10 GB. This deviates from the workspace rule that Lambda code is a zip built outside
  CDK, so `snpit_phot_aws` records the reason in its spec. Base image `public.ecr.aws/lambda/python:3.14`, CPU-only
  `torch` wheels, this package installed from PyPI at a pinned version, built and pushed by CI with a pinned tag
  (images are never built by CDK). Without a `sncosmo` 3.14 wheel by then (D24), a build stage with a C compiler
  builds it and only the result is copied into the final image.
* **Artifacts in the image** through the Hugging Face cache and `HF_HUB_OFFLINE=1` (section 5). The README section "Running in a
  container" shows the build steps, including a build-time check that fails if a file is not in the cache. No download at cold
  start: the function runs in a private subnet, and a download would go through the NAT gateway and depend on an
  outside service.
* **Load once per container:** the handler builds `ParsnipEngine` outside the handler function and reuses it. Batching
  (D17) lets one invocation classify several objects.
* **To measure at the first deployment [OPEN]:** cold start (torch import plus model load), memory, batch size, and the
  `threads` argument of `parsnip.load_model` (default 8) against Lambda's vCPUs.
* **Input assembly [OPEN, `snpit_phot_aws`]:** phrosty writes one file per band per epoch
  (`phrosty_output/prompt/<provenance>/<diaobject_id>/<mjd>/<diaobject_id>_<band>.pq`, `snpit_phot_aws` spec 002 D9).
  This package needs every observation of one object in one table, each row with its own `zpt` (section 3). Something
  upstream must assemble that table; this package does not read the pipeline's layout. With D22, the first epoch alone
  can already be classified.

---

# 9. Packaging and PyPI Release (D20)

* **Names:** distribution `roman_snpit_parsnip` (`pip install roman-snpit-parsnip`), import `snpit_parsnip`
  (`import snpit_parsnip`), repository `snpit_parsnip_classify`, CLI `snpit-parsnip-classify`. A test checks that no
  other top-level package is installed.
* **`pyproject.toml` metadata** (setuptools, as in the scaffold): `license = "BSD-3-Clause"` and
  `license-files = ["LICENSE"]` (PEP 639), `readme = "README.md"`, authors "Roman SN PIT Developers", keywords,
  classifiers (Python 3.14, Astronomy, Science/Research), `[project.urls]` (repository, issues, Hugging Face model),
  `[project.scripts]` for the CLI, `py.typed` as package data.
* **Version:** static in `pyproject.toml`, starting at `0.1.0`, read at run time with `importlib.metadata`; each release
  has a `CHANGELOG.md` section and a git tag `v<version>`.
* **Release workflow** `.github/workflows/release.yml`: on a published GitHub release, build the sdist and wheel
  (`python -m build`), check them (`twine check`), and upload with PyPI Trusted Publishing (OpenID Connect from GitHub
  Actions, no API token stored), first to TestPyPI, then to PyPI, from a protected GitHub environment. CI also builds
  and checks the distributions on every pull request. The action versions are pinned at build time.
* **Blocked while D26 holds:** PyPI rejects a distribution whose dependencies include a direct URL (the fork), so
  no release until astro-parsnip is fixed on PyPI **[OPEN]**. `twine check` and the CI build do not catch this.
* **Prepared, not released (2026-11-19):** `release.yml` and the metadata are written and the distributions are built
  and checked in CI, but no release is made yet. Registering the trusted publishers is deferred to the first release;
  a pending publisher does not reserve the name on PyPI, so registering early would gain nothing.
* **Done by a person, not an agent:** register the pending trusted publishers on PyPI and TestPyPI, create the GitHub
  environment, upload to Hugging Face, publish the release.
* **README for PyPI:** it renders on pypi.org, so it uses no relative links into the repository and states the input
  contract (including `zpt`), the labels, the trust note (D11), the single-observation caveat (section 6) and how to use
  a local or offline model. The repository is made public before the first PyPI release (D20).

---

# 10. Tests and Tooling

* **Unit tests (pure core):** band normalization (every style of D6, unknown names), dropping unknown bands with a
  warning (D13), flux passed on unchanged whatever `zpt` (D4),
  light-curve validation (a single row accepted; no positive flux rejected, D22), URI parsing, result building with
  redshift, `redshift_source`, hashes and counts, both output formats; the redshift requirement read from the
  settings (D7).
* **I/O:** `S3Fetcher` with `moto`; `HuggingFaceFetcher` with a fake download function, including offline with a
  missing file (no live Hugging Face test, D23); `sha256_of` on a known file.
* **`classify_batch` and the CLI:** against a fake `ClassifierEngine` with fixed probabilities and redshifts; a batch
  with one bad file (others still classified, exit 1); JSON Lines on stdout and nothing else (D14).
* **Integration (slow, marked):** the real default model and classifier on `1004163.parquet` (all 140 rows), on its
  first epoch only, and on a single row, checking that each gives a result with probabilities summing to 1; all five
  reference SNe in one batch with a predicted redshift and no warning; a repeat run agrees.
* `scratch/` (git-ignored) holds copies of the reference data and run scripts. `examples/example.py` and
  `examples/example.sh` are tracked.
* Conda env `snpit-parsnip-classify` (Python 3.14). `ruff`, `mypy`, `pytest`, the shared pre-commit file, `ci.yml`
  with Python 3.14, and `release.yml` (section 9).

---

# 11. Open Questions

1. D10: the LightGBM minor version the classifier was saved with.
2. The license of the artifacts on Hugging Face (section 5).
3. Section 8: light-curve assembly upstream and the Lambda measurements (for `snpit_phot_aws`).
4. D26: no PyPI release while the dependency is the fork; whether to wait for upstream or publish otherwise.

# 12. Build Order (after approval)

1. Scaffold from `snpit_mast_stager` (its `LICENSE` unchanged, D19) with the PyPI metadata and `release.yml` of
   section 9; CI green on an empty package, including the distribution build.
2. Pure core with tests (`uris`, `bands`, `lightcurve`, `result`).
3. Fetchers with tests; `ParsnipEngine`; `classify_batch` and `classify`; the CLI against a fake engine.
4. Load the default model and classifier for real (local paths); the integration tests of section 10.
5. Publish model, classifier and model card to Hugging Face (by the user); add the defaults pinned to that commit
   (D23).
6. Examples, README, CHANGELOG; a TestPyPI release, then PyPI (by the user). `release.yml` is written at step 1.
