import math

import numpy as np
import pytest
from astropy.table import MaskedColumn, Table

from snpit_parsnip.bands import model_band_lookup
from snpit_parsnip.lightcurve import (
    HOST_REDSHIFT_KEYS,
    LightCurveError,
    observation_counts,
    prepare_light_curve,
    scale_to_zeropoint,
)

LOOKUP = model_band_lookup(["f062", "f087", "f106", "f129", "f158", "f184"])


def make_table(rows=None, **meta):
    rows = rows or [
        (60000.0, "F106", 100.0, 10.0, 25.0),
        (60001.0, "Y106", 200.0, 10.0, 25.0),
        (60002.0, "J129", 300.0, 10.0, 25.0),
    ]
    table = Table(rows=rows, names=("mjd", "band", "flux", "flux_err", "zpt"))
    table.meta.update(meta)
    return table


def prepare(table, predicts_redshift=True):
    return prepare_light_curve(
        table,
        LOOKUP,
        target_zeropoint=25.0,
        predicts_redshift=predicts_redshift,
        default_object_id="file_stem",
    )


# Zero-point scaling


def test_scaling_matches_a_hand_computed_value():
    # 10**(0.4 * (25 - 27.5)) = 10**-1 = 0.1
    flux, flux_err = scale_to_zeropoint(
        np.array([1000.0]), np.array([50.0]), np.array([27.5]), target_zeropoint=25.0
    )
    np.testing.assert_allclose(flux, [100.0])
    np.testing.assert_allclose(flux_err, [5.0])


def test_scaling_uses_each_rows_own_zero_point():
    flux, flux_err = scale_to_zeropoint(
        np.array([1.0, 1.0, 1.0]),
        np.array([2.0, 2.0, 2.0]),
        np.array([25.0, 30.0, 32.5]),
        target_zeropoint=25.0,
    )
    np.testing.assert_allclose(flux, [1.0, 10**-2.0, 10**-3.0])
    np.testing.assert_allclose(flux_err, [2.0, 2 * 10**-2.0, 2 * 10**-3.0])


def test_scaling_does_not_change_its_inputs():
    flux = np.array([1000.0])
    scale_to_zeropoint(flux, np.array([1.0]), np.array([30.0]), 25.0)
    assert flux[0] == 1000.0


# A valid light curve


def test_prepared_light_curve_has_parsnip_columns_and_model_band_names():
    light_curve, messages = prepare(make_table(name="SN 1"))
    assert light_curve.colnames == ["time", "flux", "fluxerr", "band"]
    assert list(light_curve["band"]) == ["f106", "f106", "f129"]
    np.testing.assert_allclose(light_curve["time"], [60000.0, 60001.0, 60002.0])
    assert light_curve.meta["object_id"] == "SN 1"
    assert messages == []


def test_flux_and_error_are_scaled_to_the_target_zero_point():
    table = make_table(rows=[(60000.0, "F106", 1000.0, 50.0, 30.0)])
    light_curve, _ = prepare(table)
    np.testing.assert_allclose(light_curve["flux"], [10.0])
    np.testing.assert_allclose(light_curve["fluxerr"], [0.5])


def test_a_single_observation_is_accepted():
    light_curve, _ = prepare(make_table(rows=[(60000.0, "F106", 5.0, 1.0, 25.0)]))
    assert observation_counts(light_curve) == (1, 1)


def test_observation_counts_rows_and_distinct_bands():
    light_curve, _ = prepare(make_table())
    assert observation_counts(light_curve) == (3, 2)


def test_the_input_table_is_not_changed():
    table = make_table()
    prepare(table)
    assert list(table["band"]) == ["F106", "Y106", "J129"]
    assert list(table["flux"]) == [100.0, 200.0, 300.0]


def test_byte_string_bands_are_read():
    table = make_table()
    table["band"] = np.array([b"F106", b"Y106", b"J129"])
    light_curve, _ = prepare(table)
    assert list(light_curve["band"]) == ["f106", "f106", "f129"]


def test_extra_columns_are_ignored():
    table = make_table()
    table["NEA"] = [1.0, 2.0, 3.0]
    light_curve, _ = prepare(table)
    assert "NEA" not in light_curve.colnames


# Metadata


def test_object_id_falls_back_to_the_default_without_a_name():
    light_curve, _ = prepare(make_table())
    assert light_curve.meta["object_id"] == "file_stem"


def test_a_blank_name_falls_back_to_the_default():
    light_curve, _ = prepare(make_table(name="  "))
    assert light_curve.meta["object_id"] == "file_stem"


def test_a_numeric_name_becomes_a_string():
    light_curve, _ = prepare(make_table(name=1004163))
    assert light_curve.meta["object_id"] == "1004163"


def test_mwebv_is_passed_on_when_present():
    light_curve, _ = prepare(make_table(mwebv=0.05))
    assert light_curve.meta["mwebv"] == 0.05


def test_mwebv_is_left_out_when_absent():
    light_curve, _ = prepare(make_table())
    assert "mwebv" not in light_curve.meta


def test_a_non_finite_mwebv_is_rejected():
    with pytest.raises(LightCurveError, match="'mwebv' is not finite"):
        prepare(make_table(mwebv=float("nan")))


def test_a_redshift_predicting_model_gets_no_redshift_even_if_one_is_given():
    light_curve, _ = prepare(make_table(redshift_final=2.3), predicts_redshift=True)
    assert math.isnan(light_curve.meta["redshift"])
    for key in HOST_REDSHIFT_KEYS:
        assert math.isnan(light_curve.meta[key])


def test_a_model_needing_a_redshift_gets_redshift_final():
    light_curve, _ = prepare(make_table(redshift_final=2.3), predicts_redshift=False)
    assert light_curve.meta["redshift"] == 2.3
    assert not any(key in light_curve.meta for key in HOST_REDSHIFT_KEYS)


def test_a_model_needing_a_redshift_rejects_a_light_curve_without_one():
    with pytest.raises(LightCurveError, match="needs a redshift"):
        prepare(make_table(), predicts_redshift=False)


def test_a_model_needing_a_redshift_rejects_a_non_numeric_one():
    with pytest.raises(LightCurveError, match="'redshift_final' is not a number"):
        prepare(make_table(redshift_final="unknown"), predicts_redshift=False)


# Dropped rows (warnings)


def test_bands_the_model_lacks_are_dropped_with_a_message():
    rows = [
        (60000.0, "F106", 100.0, 10.0, 25.0),
        (60001.0, "F213", 100.0, 10.0, 25.0),
        (60002.0, "K213", 100.0, 10.0, 25.0),
        (60003.0, "W146", 100.0, 10.0, 25.0),
    ]
    light_curve, messages = prepare(make_table(rows=rows))
    assert list(light_curve["band"]) == ["f106"]
    assert messages == ["dropped row(s) in bands the model does not have: F146 (1), F213 (2)"]


def test_rows_with_a_non_finite_flux_or_error_are_dropped_with_a_message():
    rows = [
        (60000.0, "F106", 100.0, 10.0, 25.0),
        (60001.0, "F106", float("nan"), 10.0, 25.0),
        (60002.0, "F106", 100.0, float("inf"), 25.0),
    ]
    light_curve, messages = prepare(make_table(rows=rows))
    assert len(light_curve) == 1
    assert messages == ["dropped 2 row(s) with a non-finite flux or flux_err"]


def test_masked_flux_counts_as_non_finite():
    table = make_table()
    table["flux"] = MaskedColumn([100.0, 200.0, 300.0], mask=[False, True, False])
    light_curve, messages = prepare(table)
    assert len(light_curve) == 2
    assert messages == ["dropped 1 row(s) with a non-finite flux or flux_err"]


# Rejected light curves


@pytest.mark.parametrize("column", ["mjd", "band", "flux", "flux_err", "zpt"])
def test_a_missing_required_column_is_rejected(column):
    table = make_table()
    table.remove_column(column)
    with pytest.raises(LightCurveError, match=f"Missing required column.*{column}"):
        prepare(table)


def test_an_empty_table_is_rejected():
    with pytest.raises(LightCurveError, match="no rows"):
        prepare(make_table()[:0])


@pytest.mark.parametrize("column", ["mjd", "zpt"])
def test_a_non_finite_mjd_or_zpt_is_rejected(column):
    table = make_table()
    table[column][1] = np.nan
    with pytest.raises(LightCurveError, match=f"'{column}' has 1 non-finite"):
        prepare(table)


def test_a_non_numeric_column_is_rejected():
    table = make_table()
    table["zpt"] = ["a", "b", "c"]
    with pytest.raises(LightCurveError, match="'zpt' is not numeric"):
        prepare(table)


def test_a_band_that_is_not_a_roman_filter_is_rejected():
    rows = [(60000.0, "F106", 100.0, 10.0, 25.0), (60001.0, "lsstg", 100.0, 10.0, 25.0)]
    with pytest.raises(LightCurveError, match="'lsstg' is not a Roman filter"):
        prepare(make_table(rows=rows))


def test_no_row_left_in_the_model_bands_is_rejected():
    rows = [(60000.0, "F213", 100.0, 10.0, 25.0)]
    with pytest.raises(LightCurveError, match="No observation left"):
        prepare(make_table(rows=rows))


def test_no_positive_flux_is_rejected():
    rows = [(60000.0, "F106", -5.0, 10.0, 25.0), (60001.0, "F106", 0.0, 10.0, 25.0)]
    with pytest.raises(LightCurveError, match="positive flux"):
        prepare(make_table(rows=rows))


def test_positive_flux_only_in_a_dropped_band_is_rejected():
    rows = [(60000.0, "F106", -5.0, 10.0, 25.0), (60001.0, "F213", 50.0, 10.0, 25.0)]
    with pytest.raises(LightCurveError, match="positive flux"):
        prepare(make_table(rows=rows))
