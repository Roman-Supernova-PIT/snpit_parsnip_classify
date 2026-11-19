"""Normalize Roman band names to the ``F106`` style and match observations to a model's bands."""

from collections import Counter

import numpy as np

ROMAN_PREFIX = "roman::"

# Each Roman filter by its number, with the letter of its traditional name (Y106, J129, ...).
ROMAN_FILTER_LETTERS: dict[str, str] = {
    "062": "R",
    "087": "Z",
    "106": "Y",
    "129": "J",
    "146": "W",
    "158": "H",
    "184": "F",
    "213": "K",
}


class BandError(ValueError):
    """A band name that is not a Roman filter."""


def normalize_band(name: str) -> str:
    """Return a Roman band name in the ``F106`` style.

    ``Y106``, ``Y106-Y``, ``f106``, ``roman::f106`` and ``F106`` all become ``F106``.

    Parameters
    ----------
    name : str
        A band name in any of the accepted styles.

    Returns
    -------
    str
        ``F`` followed by the filter's three digits.

    Raises
    ------
    BandError
        If the name is not one of the Roman filters.
    """
    text = name.strip()
    if text.lower().startswith(ROMAN_PREFIX):
        text = text[len(ROMAN_PREFIX) :]
    # "Y106-Y" carries the filter letter again after a dash.
    text = text.partition("-")[0].upper()
    letter = text[:1]
    number = text[1:]
    known_letter = ROMAN_FILTER_LETTERS.get(number)
    is_roman_filter = known_letter is not None and letter in ("F", known_letter)
    if not is_roman_filter:
        known = ", ".join(f"F{digits}" for digits in ROMAN_FILTER_LETTERS)
        raise BandError(f"Band {name!r} is not a Roman filter (known: {known})")
    return f"F{number}"


def model_band_lookup(model_bands: list[str]) -> dict[str, str]:
    """Map each of a model's bands, normalized, to the model's own spelling.

    Parameters
    ----------
    model_bands : list of str
        The model's ``bands`` setting, for example ``["f062", "f087", ...]``.

    Returns
    -------
    dict of str to str
        Normalized name (``F062``) to the model's name (``f062``).

    Raises
    ------
    BandError
        If a model band is not a Roman filter, or two model bands are the same filter.
    """
    lookup: dict[str, str] = {}
    for model_band in model_bands:
        normalized = normalize_band(model_band)
        if normalized in lookup:
            raise BandError(
                f"Model bands {lookup[normalized]!r} and {model_band!r} are the same filter"
            )
        lookup[normalized] = model_band
    return lookup


def split_by_model_bands(
    normalized_bands: list[str], model_lookup: dict[str, str]
) -> tuple[np.ndarray, dict[str, int]]:
    """Find the observations in the model's bands, and count the others by band.

    Parameters
    ----------
    normalized_bands : list of str
        Each observation's band, already normalized.
    model_lookup : dict of str to str
        The model's bands, from `model_band_lookup`.

    Returns
    -------
    keep : numpy.ndarray of bool
        True for each observation in one of the model's bands.
    dropped : dict of str to int
        Number of observations per band the model does not have, sorted by band.
    """
    keep = np.array([band in model_lookup for band in normalized_bands], dtype=bool)
    dropped_bands = [band for band in normalized_bands if band not in model_lookup]
    dropped = dict(sorted(Counter(dropped_bands).items()))
    return keep, dropped
