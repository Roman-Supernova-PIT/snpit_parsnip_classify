import numpy as np
import pytest

from snpit_parsnip.bands import BandError, model_band_lookup, normalize_band, split_by_model_bands

DEFAULT_MODEL_BANDS = ["f062", "f087", "f106", "f129", "f158", "f184"]


@pytest.mark.parametrize(
    "name", ["F106", "f106", "Y106", "y106", "Y106-Y", "roman::f106", "ROMAN::F106", " F106 "]
)
def test_every_style_of_one_filter_becomes_f106(name):
    assert normalize_band(name) == "F106"


@pytest.mark.parametrize(
    ("traditional", "expected"),
    [
        ("R062", "F062"),
        ("Z087", "F087"),
        ("Y106", "F106"),
        ("J129", "F129"),
        ("H158", "F158"),
        ("F184", "F184"),
        ("K213", "F213"),
        ("W146", "F146"),
    ],
)
def test_traditional_names_map_to_their_filter(traditional, expected):
    assert normalize_band(traditional) == expected


@pytest.mark.parametrize(
    "name", ["", "F", "F999", "J106", "106", "g", "lsstg", "F1060", "roman::", "Y106X"]
)
def test_a_name_that_is_not_a_roman_filter_is_rejected(name):
    with pytest.raises(BandError, match="not a Roman filter"):
        normalize_band(name)


def test_model_lookup_keeps_the_model_spelling():
    lookup = model_band_lookup(DEFAULT_MODEL_BANDS)
    assert lookup == {
        "F062": "f062",
        "F087": "f087",
        "F106": "f106",
        "F129": "f129",
        "F158": "f158",
        "F184": "f184",
    }


def test_model_lookup_accepts_the_roman_prefix():
    assert model_band_lookup(["roman::f106"]) == {"F106": "roman::f106"}


def test_model_lookup_rejects_a_filter_listed_twice():
    with pytest.raises(BandError, match="same filter"):
        model_band_lookup(["f106", "roman::f106"])


def test_split_keeps_model_bands_and_counts_the_others():
    lookup = model_band_lookup(DEFAULT_MODEL_BANDS)
    keep, dropped = split_by_model_bands(["F106", "F213", "F146", "F213", "F062"], lookup)
    np.testing.assert_array_equal(keep, [True, False, False, False, True])
    assert dropped == {"F146": 1, "F213": 2}


def test_split_with_every_band_in_the_model_drops_nothing():
    lookup = model_band_lookup(DEFAULT_MODEL_BANDS)
    keep, dropped = split_by_model_bands(["F106", "F158"], lookup)
    assert keep.all()
    assert dropped == {}
