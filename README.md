# snpit_parsnip_classify

Classify transient light curves with [ParSNIP](https://github.com/kboone/parsnip): for each light curve, the most
probable type, every type's probability and ParSNIP's redshift. A command-line tool and a Python library, to be
published on PyPI as `roman_snpit_parsnip`. Part of the Roman Supernova Project Infrastructure Team (SNPIT) software.

Under development.

The model must predict its own redshift: a model that needs a redshift for each light curve is rejected when it is
loaded. Each result reports the redshift with `redshift_source` (`"predicted"`; `"input"` is reserved for models that
take a redshift, once they are supported). The quoted `redshift_error` is ParSNIP's own and underestimates the scatter
of the predicted redshifts.

## Installation

Python 3.14 is required. Two dependencies, `sncosmo` and `extinction`, have no Python 3.14 wheels on PyPI yet, so pip
compiles them from source: a C compiler must be installed (Xcode Command Line Tools on macOS, `gcc` on Linux).

```bash
conda env create -f environment.yml
conda activate snpit-parsnip-classify
```

`astro-parsnip` is installed from a fork at a pinned commit
([benjaminrose/parsnip](https://github.com/benjaminrose/parsnip), branch `fix-extra-input-data`) until a release on
PyPI can run models that predict their own redshift, so `git` is needed to install. pip does not replace an
`astro-parsnip` 1.4.3 that is already installed from PyPI (same version); replace it with:

```bash
pip install --force-reinstall --no-deps "astro-parsnip @ git+https://github.com/benjaminrose/parsnip.git@b6f52f50515f5877122b806cd613c1b3a15d3a9f"
```

## Running in a container

In a container (AWS Lambda, ECS, a batch job) the model and classifier are downloaded from Hugging Face **once, when
the image is built**, and stored in the image as a Hugging Face cache. At run time `HF_HUB_OFFLINE=1` stops every
network call: a model given as `hf://<repo>/<file>@<full commit hash>` is read from the cache in the image, so a new
container never downloads it. Pin the full 40-character commit hash: it names exactly the files that were tested, and
the lookup goes straight to them. (A branch or tag also resolves offline, through the cache's record of the commit it
pointed to at build time, but the name alone does not say which files that was.) If a file is missing from the image,
classification fails at once with a clear error instead of trying to download it.

A sketch of the steps (not a tested Dockerfile; adapt the base image and install steps):

```dockerfile
FROM public.ecr.aws/lambda/python:3.14

# A C compiler builds sncosmo and extinction (no Python 3.14 wheels); git installs astro-parsnip from its fork.
RUN dnf install -y gcc git && dnf clean all
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install "roman-snpit-parsnip @ git+https://github.com/Roman-Supernova-PIT/snpit_parsnip_classify.git@<release tag>"

# Download the model and classifier into a cache inside the image, pinned to one commit.
ARG HF_REPO=Roman-Supernova-PIT/snpit-parsnip
ARG HF_REVISION=<full commit hash>
ENV HF_HUB_CACHE=/opt/hf-cache
RUN hf download "$HF_REPO" \
      roman_epoch245_noz_zp314_sncosmo_filters.pt \
      roman_epoch245_noz_zp314_sncosmo_filters_classifier.pkl \
      --revision "$HF_REVISION" --cache-dir "$HF_HUB_CACHE"

# From here on, no network access to Hugging Face.
ENV HF_HUB_OFFLINE=1

# Fail the build if a file is not in the cache.
RUN python -c "from huggingface_hub import hf_hub_download as get; \
[get('$HF_REPO', f, revision='$HF_REVISION') for f in \
('roman_epoch245_noz_zp314_sncosmo_filters.pt', 'roman_epoch245_noz_zp314_sncosmo_filters_classifier.pkl')]"
```

Then point the classifier at the cached files with the same pinned URIs:

```bash
snpit-parsnip-classify \
  --model "hf://Roman-Supernova-PIT/snpit-parsnip/roman_epoch245_noz_zp314_sncosmo_filters.pt@<full commit hash>" \
  --classifier "hf://Roman-Supernova-PIT/snpit-parsnip/roman_epoch245_noz_zp314_sncosmo_filters_classifier.pkl@<full commit hash>" \
  lightcurve.parquet
```

The image tag then pins the code and the model together: a new model means a new commit hash, and a new image. The
same works with plain files copied into the image and passed as local paths (`--model /opt/model/<file>.pt`).

## Tests

```bash
pytest
```

The integration tests load the real model and classifier and are skipped unless three environment variables name local
files: `SNPIT_PARSNIP_TEST_MODEL` (`.pt`), `SNPIT_PARSNIP_TEST_CLASSIFIER` (pickle) and `SNPIT_PARSNIP_TEST_DATA` (a
folder of reference light curves including `1004163.parquet`). Run only those with `pytest -m integration`.
