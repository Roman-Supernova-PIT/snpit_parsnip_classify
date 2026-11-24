# snpit_parsnip_classify - Logbook

### 2026-11-17: design spec 001 proposed

- **Trigger (user):** a build prompt for a ParSNIP classification CLI, to become the classification step of the
  photometry pipeline and to run standalone.
- **Found in the reference files (`parsnip-ref/`):** classification needs two artifacts, the ParSNIP model (`.pt`) and
  a trained `parsnip.Classifier` (LightGBM), which the reference notebook trains from a predictions CSV that is not in
  the reference files; parsnip 1.4.3 can save and load a trained classifier (`Classifier.write`/`load`, pickle).
  `roman_epoch350.pt` needs conversion (drop `epoch_size`, rename `roman::` bands) and has `predict_redshift` false.
  The example file's bands are `F106` style, which the notebook's band map does not handle. The notebook rescales
  `flux` by `10**(0.4*(27.5 - zpt))` although the file says `flux` is already FLUXCAL.
- **Decided (user):** a correct model will be supplied, so the current `.pt` is not converted or tested now (D9); use
  the `flux` column as given, since FLUXCAL will not always be available (D4); normalize bands to `F106` style (D6);
  assume no redshift (D7); numpy-style docstrings for this package only (D3); a design spec here and the scaffold
  from `snpit_mast_stager` (D1); the Lambda container is outlined here and built later in `snpit_phot_aws` (section 7).
- **Proposed, open:** Hugging Face Hub as the default artifact host, pinned by commit and SHA-256, over a default S3
  URI: a standalone user cannot read the per-stage pipeline bucket (D5). Inside Lambda, the artifacts are baked into
  the image (no download from a private subnet at cold start). Drop observations in bands the model lacks (D13).
- **Consequence recorded:** with flux as given, the classifier's `luminosity` feature depends on the flux scale, so a
  light curve must be on one flux scale, the one the classifier was trained on (D4).

### 2026-11-18: spec 001 draft 2

- **Decided (user):** artifacts from a public Hugging Face repository, and found locally when built into a container
  (D5); observations in bands the model lacks are dropped with a warning, never an error (D13); the default model is
  `roman_epoch250_noz_sncosmo_filters.pt` (D9).
- **Container lookup:** the Hugging Face cache is baked into the image with `HF_HUB_OFFLINE=1`, so `hf_hub_download`
  returns the file with no HTTP call and the same pinned default works everywhere. Considered: a package-specific
  environment variable naming a local folder; rejected, because it adds a second lookup path and the package would read
  the environment. The SHA-256 per artifact was dropped: a pinned Hugging Face commit cannot change.
- **Checked the new model** without running its pickle (restricted unpickler, no `torch` installed): `(settings,
  state_dict)` format, `predict_redshift` true, `input_redshift` false, bands `f062`..`f184`, `zeropoint` 25.0, no
  `epoch_size`. Not yet loaded by `parsnip.load_model`.
- **Found:** no classifier exists for this model (the notebook's was trained on `roman_epoch350.pt`'s features); parsnip
  and LightGBM print to stdout, so the CLI redirects them to stderr (D14); `parsnip.load_model` treats a path without a
  `.` as a built-in model name.

### 2026-11-18 (later): spec 001 draft 3

- **Decided (user):** the package trains and saves the classifier for the default model (D18); provenance in each
  result is the model's and classifier's name and SHA-256 (D15); ParSNIP's redshift in each result (D16); batch input
  over several light-curve files (D17); BSD 3-Clause, copyright "Roman Supernova PIT" (D19); PyPI distribution
  `roman_snpit_parsnip` (D20).
- **Chosen with reasons:** JSON Lines on stdout, so a single input prints exactly the one object of the build prompt
  and a batch streams; considered a JSON array (one shape for every run, but not streamable and a single input becomes
  a list). In a batch a failed file is reported and set aside and the exit code is 1 (at-least-once rule: never
  swallowed); considered stopping at the first failure. The training CLI reads an `lcdata` HDF5 dataset (ParSNIP's own
  training format), and a tracked script converts SNANA output to it. Static version plus PyPI Trusted Publishing
  (no stored token).
- **Found:** the PyPI name was free on 2026-11-18. The scaffold's `LICENSE` names "Roman Supernova Project
  Infrastructure Team", so this repository's `LICENSE` is an exception to the byte-identical rule. Training on SNANA
  simulations fixes the input flux scale to AB zero point 27.5 (D4). The classifier is a pickle of LightGBM and
  scikit-learn objects, so those are pinned (D10). Training data: sundial is on the Duke HPC only; the Roman
  Hourglass/PLAsTiCC-model SNANA simulations are on the user's machine. No conda and no `torch` on this machine yet.

### 2026-11-18 (later, 2): spec 001 draft 4

- **Decided (user):** the `LICENSE` stays byte-identical to the other repositories (BSD 3-Clause, "Roman Supernova
  Project Infrastructure Team"), replacing the "Roman Supernova PIT" exception of draft 3 (D19); import name
  `snpit_parsnip` (D20); Hugging Face owner `Roman-Supernova-PIT`; the repository is made public before the first PyPI
  release.
- **Suggested and accepted on the user's request:** Hugging Face repository `Roman-Supernova-PIT/snpit-parsnip` (D21):
  named after the package, not one model, so later models are new files and commits in the same repository; file names
  carry the model's identity so a model and its classifier pair by name. Considered: one repository per model
  (`roman-epoch250-noz`), clearer per model but a new repository and a new default location for every model.

### 2026-11-18 (later, 3): spec 001 draft 5

- **Decided (user):** the default classifier is the supplied `roman_parsnip_classifier.pkl` (D18), so the training
  command of draft 3 is dropped; flux and its error are scaled per row by `10**(0.4 * (25 - zpt))` (D4, replacing "flux
  as given"); a single observation must be classifiable (D22).
- **Checked the classifier** without running its pickle (it imports only `parsnip`, `lightgbm`, `sklearn` and `numpy`
  classes): 10 LightGBM folds, 9 classes (`91bg CCSN KN SLSN SN1a TDE iax ilot pisn`), 11 features, scikit-learn
  1.9.0, LightGBM model format v4. Nothing in it records which ParSNIP model or flux scale it was trained on: open.
- **Checked the zero point on `1004163.parquet`:** with the per-row `zpt` the brightest points are 27.4 to 28.7 mag,
  plausible at z = 2.30; read as FLUXCAL they would be about 22 mag. The file's "SNANA FLUXCAL" description is wrong.
- **Checked ParSNIP with one observation (source of 1.4.3):** preprocessing needs only one row in a model band within
  the time window; it divides every flux by the brightest flux (S/N > 5 if any), so a light curve whose brightest flux
  is not positive cannot be classified and is rejected with a reason. Each result now carries `n_observations` and
  `n_bands`. Target zero point read from the model's `zeropoint` setting rather than a constant, so a model with
  another setting scales to its own.

### 2026-11-18 (later, 4): spec 001 draft 6

- **Confirmed (user):** the default classifier was trained on `roman_epoch250_noz_sncosmo_filters.pt`'s features, with
  training fluxes scaled to zero point 25. Recorded in spec section 6; the model card must state both facts for any
  future model and classifier pair, because a mismatched pair loads and runs and gives wrong probabilities silently.

### 2026-11-18 (later, 5): spec 001 approved

- **Approved (user):** draft 6. Next: the build order of spec section 12.

### 2026-11-19: spec 001 draft 7

- **Decided (user):** no default artifacts until they are on Hugging Face; `--model` and `--classifier` are required
  (D23). Considered: a placeholder default (fails every run that omits the paths). `HuggingFaceFetcher` is built and
  tested against a fake download function only. `sncosmo` and `extinction` are installed by pip from source on 3.14
  (D24); considered: conda-forge builds in `environment.yml` (an exception to the workspace rule). The user asks the
  `sncosmo` developers for a 3.14 wheel before the AWS deployment. The PyPI release is prepared (`release.yml`, build
  checks in CI) but not made; the trusted publishers are registered at the first release.
- **Decided (user):** `pandas` and `pyarrow` are runtime dependencies (D10): astropy 8.0.3's Parquet reader requires
  both, and no other dependency installs them (found when the environment was built and `1004163.parquet` failed to
  read). Considered: reading with `pyarrow` alone and decoding astropy's metadata in the package (more code, tied to
  astropy's storage format).
- **Found:** a PyPI pending publisher does not reserve the project name (PyPI docs), so registering it early gains
  nothing.
- **Done:** first commit on `main` of `snpit_parsnip_classify` (`LICENSE`, `.gitignore`, a short README), authorized
  by the user, so the scaffold can go through a pull request.

### 2026-11-19 (later): build step 2, pure core

- **Built:** `uris`, `bands`, `lightcurve`, `result` with unit tests (104 tests).
- **Found in parsnip 1.4.3's source:** a model with `predict_redshift` reads `hostgal_specz`, `hostgal_photoz` and
  `hostgal_photoz_err` from every light curve's metadata and fails without them; with `input_redshift` false they only
  enter the training loss, so they are sent as NaN (spec section 3). A model with both settings true needs a host
  photo-z as an encoder input; the engine rejects it (step 3). `lcdata` requires unique `object_id`s in a dataset, so
  `classify_batch` must give each light curve a unique internal id and map results back (step 3), since two files may
  carry the same `name`. lcdata's column aliases do not include `flux_err`, so the prepared light curve uses
  lcdata's own names (`time`, `flux`, `fluxerr`, `band`).
- **Chosen with reasons:** a non-finite `mwebv` or `redshift_final` fails the file (ParSNIP would return NaN
  silently); a non-finite probability or redshift fails the file rather than writing `NaN`, which is not valid JSON.
  Warnings are returned as messages by the pure core and printed by the shell (step 3). An `hf://` location without
  `@revision` is accepted (the repository's default branch); only the package defaults must be pinned.
- **Decided (user):** `astropy` is declared as a runtime dependency (D10), since `lightcurve.py` imports it directly
  (it was already installed through `astro-parsnip`). mypy has an override for it (no type information).

### 2026-11-19 (later, 2): build step 3, fetchers, engine, classify and CLI

- **Built:** `fetch` (local, S3, Hugging Face; `sha256_of`), `engine` (`ClassifierEngine`, `ParsnipEngine`),
  `classify` (`classify_batch`, `classify`, `load_engine`, `run_batch`), `cli`; 159 tests, with moto, a fake Hugging
  Face download function and a fake engine.
- **Chosen with reasons:** each light curve is preprocessed by `parsnip.preprocess_light_curve` on its own, so a light
  curve ParSNIP rejects fails alone instead of failing the batch, and ParSNIP's `multiprocessing.Pool` preprocessing
  (which does not work in Lambda) is never used. `ParsnipEngine` uses 1 PyTorch thread by default (spec section 8:
  measure). Inside a batch each light curve's `object_id` is `input-<position>`, mapped back to the real id. Warnings
  go through the `snpit_parsnip` logger; the CLI prints them to stderr. The CLI redirects both `sys.stdout` and file
  descriptor 1 to stderr while classifying, since LightGBM prints from C. `mwebv` defaults to 0 when absent (lcdata
  stacks every light curve's metadata into one table, so all need the same keys).
- **Found, blocking:** parsnip 1.4.3 (the latest on PyPI, and LSSTDESC/parsnip `main` on 2026-11-19) fails in
  `ParsnipModel._get_data` for every model with `input_redshift` false (`extra_input_data` is never set:
  `UnboundLocalError`). The default model has `input_redshift` false and an encoder with 12 input channels (6 bands x
  2, no redshift input), so it was trained with a patched parsnip. With that one line added
  (`extra_input_data = []`, a scratch copy of parsnip only), the CLI runs end to end.
- **Found, for the user:** with that patch, `1004163.parquet` (an SN Ia at z = 2.297) is classified TDE (0.83) with a
  predicted redshift 1.933 +/- 0.008; luminosity -11.07. Scaling its fluxes to zero point 27.5 instead of 25 changes
  luminosity by exactly -2.5 mag but no probability, which suggests features outside the classifier's training range.
  76 of its 140 observations fall inside ParSNIP's time window. scikit-learn 1.9.1 warns that the classifier was saved
  with 1.9.0.

### 2026-11-19 (later, 3): why 1004163 was misclassified; training script

- **Found:** the deployed pair is mismatched. `roman_parsnip_classifier.pkl` was trained on predictions of
  `roman_epoch350` (`input_redshift` true, `predict_redshift` false), not of `roman_epoch250_noz`. With epoch350, the
  true redshift and the Parquet fluxes as they are, all five SNe Ia in `parsnip-ref` are classified SN1a (0.70 to
  0.97), and their features equal the rows of `roman_sundial_predictions_full.csv` to 1e-4. No classifier exists for
  the no-z model.
- **Found, affects spec section 3:** the Parquet `flux` column is already on one common scale (deep and wide visits of
  2344746 agree unscaled), the same as the SNANA `FLUXCAL` the models were trained on. The `zpt` column is each
  exposure's instrumental zero point. Rescaling by `zpt` is wrong. The training used `redshift_helio` and `mwebv = 0`
  (no Milky Way correction); `redshift_final` or the file's `mwebv` move the features by 3e-3 to 1e-2.
- **Found:** astro-parsnip 1.4.3 `Classifier.train` passes `verbose=` to `LGBMClassifier.fit`, which LightGBM 4
  removed (a second upstream fix). parsnip has no Roman bands in `instruments.band_info`, so a new Roman model cannot be
  built without registering them (the existing models: background correction off, MW correction on).
- **Found, macOS:** PyTorch and LightGBM load two OpenMP runtimes. LightGBM imported first makes multi-threaded PyTorch
  segfault; PyTorch imported first makes unpickling the classifier segfault. `import parsnip` imports LightGBM first,
  so `ParsnipEngine(threads > 1)` would crash on macOS. Not checked on Linux.
- **Built (outside the package):** `parsnip-ref/train_parsnip.py` with `convert`, `train-model`, `predict` and
  `train-classifier`. Retraining the classifier from the CSV reproduces the existing one (top class agrees on 99.8% of
  rows). `train-model` and `predict` were smoke-tested on the five Parquet files only (1 epoch); the SNANA reader is
  untested (no simulation here).

### 2026-11-19 (later, 4): interim epoch350 at z = 1; flux unscaled

- **Checked:** `parsnip-ref/roman_parsnip_classifier_2.pkl` is byte-identical to `roman_parsnip_classifier.pkl`
  (same SHA-256), so it is still the epoch350 classifier.
- **Decided (user):** until the trainer provides a no-z model with its classifier, run `roman_epoch350` (converted to
  `parsnip-ref/roman_epoch350_converted.pt` by `train_parsnip.py convert`) with `roman_parsnip_classifier.pkl`, and
  hard-code z = 1.0 for every light curve (D7). Warn on stderr once per batch, in each result's new `warnings` field,
  in `--help` and in the README.
- **Decided (user):** stop rescaling by `zpt` (D4); `zpt` is no longer required.
- **Built (package, uncommitted):** `ASSUMED_REDSHIFT` and its warning in `lightcurve.py`; `scale_to_zeropoint` and
  `ModelSettings.zeropoint` removed; `warnings` in results. 160 tests pass; ruff, mypy, pre-commit clean.
- **Result on the five SNe Ia, CLI, z = 1:** 233090 (z 1.05) SN1a 0.97, 2537103 (z 0.63) SN1a 0.93; 1004163 (z 2.30),
  1818727 (z 2.44) and 2344746 (z 1.50) iax 0.65 to 0.86. With `zpt` rescaling none would be SN1a.
- **Still open:** the file's `mwebv` is still passed on, though training used `mwebv = 0` (features move 3e-3 to 1e-2);
  the macOS OpenMP crash with `threads > 1`.
- **Decided (user), later:** force `mwebv = 0` for every light curve to match the training of epoch350 and its
  classifier (D25); added as open question 4, since a new model may be trained with the Milky Way correction. The
  five SNe keep the same classes (probabilities move by up to 0.005).

### 2026-11-24: design moved into the package repository

- **Decided (user):** the design docs belong to this analysis package, not to the pipeline. Moved `PACKAGE_SCOPE.md`,
  `LOG.md` and `design/001_classifier_cli.md` from `snpit_pipeline_design/snpit_parsnip_classify/` (branch
  `u/benjaminrose/parsnip-classify-design`, never merged; its PR was closed and its remote branch is gone) to `.claude/`
  of `snpit_parsnip_classify`, as they were including the uncommitted edits of 2026-11-19. Git history did not move.
- **Changed:** `CLAUDE.md` now points to `.claude/`; `../snpit_pipeline_design/CLAUDE.md` (workspace rules) is read
  when present but no longer required. Spec draft 8: D1 says where the design lives. `PACKAGE_SCOPE.md` brought in
  line with D4, D7, D9 and D25.
- **Left alone:** the copies and the `repos.txt`/README registration on the local design branch in
  `snpit_pipeline_design` (nothing deleted there).

### 2026-11-24: build step 4, integration tests

- **Decided (user):** artifacts come from environment variables and the tests skip without them (CI skips them); the
  interim epoch350 pair is used; beyond section 10, check all five reference SNe in one batch, the z = 1 warning, and
  that a repeat run agrees. No check of which class comes out (it will change with the model).
- **Assumed:** a third variable, `SNPIT_PARSNIP_TEST_DATA`, names the folder of reference light curves, since section
  10 keeps them out of git. "First epoch" is every row within 1 day of the first `mjd`; the "single row" is the
  brightest row in a model band.
- **Built:** `tests/test_integration.py` (7 tests, marker `integration`). With the converted epoch350 and
  `roman_parsnip_classifier.pkl` all 7 pass locally in about 10 s, including the single-row light curve (D22).

### 2026-11-24 (later): the no-z model and its classifiers; parsnip fork

- **Found in `Roman_Earlylc_Classifications` (commit `e217dcd`):** a newly trained no-z model
  `using_parsnip/roman_epoch245_noz_zp314_sncosmo_filters.pt` (`predict_redshift` true, `input_redshift` false, sncosmo
  bands, `zeropoint` 31.4) with two classifiers, `roman_parsnip_classifier_multiclass.pkl` (the 9 labels of D8) and
  `roman_parsnip_classifier_1aonly.pkl` (`SN1a`, `Other`). The top-level `roman_noz_epoch250_parsnip.pt` has the same
  weights as the old `roman_epoch250_noz` with `roman::` band names; `old_files/roman_parsnip_classifier.pkl` is the
  epoch350 classifier. The pickles import only parsnip, lightgbm, sklearn, numpy and torch storage classes.
- **Checked:** with the parsnip fix, the CLI classifies all five reference SNe Ia as SN1a with both classifiers
  (multiclass 0.64 to 0.95), predicted redshifts within 0.10 of the truth (quoted errors about 0.01, too small), no
  warnings; `1019518` gives the trainer's notebook result (1a-only 0.98677). `zeropoint` enters ParSNIP only in the
  `luminosity` feature, so 31.4 is a constant offset that the classifier was trained with.
- **Decided (user):** the multiclass classifier is the default (D18); the trainer confirmed both classifiers were
  trained on this model's predictions from unscaled `FLUXCAL` with `mwebv` = 0 (D25 kept); update the spec, remove the
  z = 1 hard-coding and move the integration tests to the new pair.
- **Decided (user):** fork parsnip to `benjaminrose/parsnip`, apply the one-line fix (`extra_input_data = []`), and
  depend on that commit until PyPI is fixed (D26). Done: branch `fix-extra-input-data` (commit `b6f52f5`, on upstream
  `main`, which differs from v1.4.3 only in CI files). `pip install -e .` does not replace an installed astro-parsnip
  1.4.3 (same version); `pip install --force-reinstall --no-deps` with the URL does.
- **Raised, [OPEN]:** PyPI rejects uploads with direct-URL dependencies, so D26 blocks the PyPI release. Also open:
  what a model with `input_redshift` true does once z = 1 is gone (D7).

### 2026-11-24 (later, 2): redshift requirement; z = 1 removed

- **Decided (user):** design now for models that take a redshift later, without building the input: the engine names
  each model's `RedshiftRequirement` (`NONE`, `REDSHIFT`, `HOST_PHOTOZ`) and loads only `NONE`; the redshift input
  comes later as an optional argument of `classify_batch` (additive). Considered: reading `redshift_final` now (ties
  the package to one source before the source is known).
- **Decided (user):** `redshift_source` in every result now (`"predicted"`, later `"input"`), so consumers handle it
  before it varies. Corrected while writing: a `HOST_PHOTOZ` model still predicts its redshift, so the source has two
  values, not three.
- **Found (parsnip source):** every model with `predict_redshift` false reads `meta['redshift']`, whatever
  `input_redshift` is, so `REDSHIFT` is defined by `predict_redshift` false.
- **Built:** `ASSUMED_REDSHIFT` and its warning removed; `prepare_light_curve` lost `predicts_redshift`; the redshift
  keys are set only in `_parsnip_metadata`. 163 unit tests pass; the 7 integration tests pass with the no-z pair;
  `roman_epoch350` is rejected at load (exit 1, requirement `redshift`).

### 2026-11-24 (later, 3): review fixes on PR 6

- **Fixed:** `ParsnipEngine.load` now checks the model's settings before unpickling the classifier and keeps neither
  artifact unless both load and the model is supported, so a rejected model cannot reach `classify()` (it raised a raw
  `KeyError` there). `run_batch` checks the redshift requirement too, for engines other than `ParsnipEngine`; both use
  `check_redshift_requirement`.
- **Fixed:** the redshift-source values are defined once in `result.py` (`REDSHIFT_PREDICTED`, `REDSHIFT_INPUT`).
- **Corrected:** the README said a branch or tag revision needs the network offline; huggingface_hub 2.4.0 resolves it
  from the cached `refs/` record. The full commit hash is still recommended, because it names the tested files.
