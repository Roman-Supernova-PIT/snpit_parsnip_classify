# snpit_parsnip_classify

Classify transient light curves with [ParSNIP](https://github.com/kboone/parsnip): for each light curve, the most
probable type, every type's probability and ParSNIP's redshift. A command-line tool and a Python library, to be
published on PyPI as `roman_snpit_parsnip`. Part of the Roman Supernova Project Infrastructure Team (SNPIT) software.

Under development.

## Installation

Python 3.14 is required. Two dependencies, `sncosmo` and `extinction`, have no Python 3.14 wheels on PyPI yet, so pip
compiles them from source: a C compiler must be installed (Xcode Command Line Tools on macOS, `gcc` on Linux).

```bash
conda env create -f environment.yml
conda activate snpit-parsnip-classify
```
