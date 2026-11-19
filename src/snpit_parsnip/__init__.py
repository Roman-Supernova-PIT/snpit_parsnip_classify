"""Classify transient light curves with ParSNIP."""

from importlib.metadata import version

__version__: str = version("roman_snpit_parsnip")

from snpit_parsnip.classify import classify, classify_batch  # noqa: E402

__all__ = ["__version__", "classify", "classify_batch"]
