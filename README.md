# snpit_parsnip_classify

Classify transient light curves with [ParSNIP](https://github.com/kboone/parsnip): for each light curve, the most
probable type, every type's probability and ParSNIP's redshift. A command-line tool and a Python library, to be
published on PyPI as `roman_snpit_parsnip`. Part of the Roman Supernova Project Infrastructure Team (SNPIT) software.

Under development.

> **Temporary: every light curve is classified at redshift z = 1.** The only classifier available matches a model
> that takes the redshift as input (`roman_epoch350`), and the pipeline has no redshift for a transient yet. With such
> a model the package fixes z = 1.0, prints a warning to stderr and lists it under `warnings` in every result.
> Classifications of objects far from z = 1 are unreliable. This goes away once a model that predicts its own redshift
> has a matching classifier.

## Installation

Python 3.14 is required. Two dependencies, `sncosmo` and `extinction`, have no Python 3.14 wheels on PyPI yet, so pip
compiles them from source: a C compiler must be installed (Xcode Command Line Tools on macOS, `gcc` on Linux).

```bash
conda env create -f environment.yml
conda activate snpit-parsnip-classify
```

## Tests

```bash
pytest
```

The integration tests load the real model and classifier and are skipped unless three environment variables name local
files: `SNPIT_PARSNIP_TEST_MODEL` (`.pt`), `SNPIT_PARSNIP_TEST_CLASSIFIER` (pickle) and `SNPIT_PARSNIP_TEST_DATA` (a
folder of reference light curves including `1004163.parquet`). Run only those with `pytest -m integration`.
