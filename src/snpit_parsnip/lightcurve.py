"""Turn an input light-curve table into the light curve that ParSNIP reads."""

import math
from typing import Any

import numpy as np
from astropy.table import Table

from snpit_parsnip.bands import normalize_band, split_by_model_bands

REQUIRED_COLUMNS: tuple[str, ...] = ("mjd", "band", "flux", "flux_err", "zpt")

# ParSNIP reads these host-galaxy keys from every light curve of a model that predicts its own
# redshift. They feed only its training loss, or an encoder input when `input_redshift` is also
# set, which this package does not support.
HOST_REDSHIFT_KEYS: tuple[str, ...] = ("hostgal_specz", "hostgal_photoz", "hostgal_photoz_err")


class LightCurveError(ValueError):
    """A light curve that cannot be classified."""


def scale_to_zeropoint(
    flux: np.ndarray, flux_err: np.ndarray, zpt: np.ndarray, target_zeropoint: float
) -> tuple[np.ndarray, np.ndarray]:
    """Scale each measurement to the target zero point: ``x * 10**(0.4 * (target - zpt))``.

    Parameters
    ----------
    flux, flux_err : numpy.ndarray
        Flux and its uncertainty, each on its own row's zero point.
    zpt : numpy.ndarray
        AB zero point of each row.
    target_zeropoint : float
        Zero point of the result, the model's ``zeropoint`` setting.

    Returns
    -------
    flux, flux_err : numpy.ndarray
        New arrays on the target zero point; the inputs are not changed.
    """
    factor = 10.0 ** (0.4 * (target_zeropoint - zpt))
    return flux * factor, flux_err * factor


def prepare_light_curve(
    table: Table,
    model_lookup: dict[str, str],
    target_zeropoint: float,
    predicts_redshift: bool,
    default_object_id: str,
) -> tuple[Table, list[str]]:
    """Validate an input table and build the light curve ParSNIP reads.

    The result has the columns ``time``, ``flux``, ``fluxerr`` and ``band`` (the model's
    spelling), with flux on the model's zero point, and the metadata ParSNIP needs.

    Parameters
    ----------
    table : astropy.table.Table
        One object's observations: ``mjd``, ``band``, ``flux``, ``flux_err``, ``zpt``, and
        optional metadata ``name``, ``mwebv`` and ``redshift_final``.
    model_lookup : dict of str to str
        The model's bands, from `snpit_parsnip.bands.model_band_lookup`.
    target_zeropoint : float
        The model's ``zeropoint`` setting.
    predicts_redshift : bool
        The model's ``predict_redshift`` setting. If False, ``redshift_final`` is required.
    default_object_id : str
        Object id to use when the metadata has no ``name``, usually the file stem.

    Returns
    -------
    light_curve : astropy.table.Table
        The light curve for ParSNIP; the input table is not changed.
    warnings : list of str
        One message per kind of dropped rows, empty if none were dropped.

    Raises
    ------
    LightCurveError
        If a required column is missing, the table is empty, ``mjd`` or ``zpt`` is not
        finite, a band is not a Roman filter, no row is left in the model's bands, no flux is
        positive, or the model needs a redshift that the metadata lacks.
    """
    _check_columns(table)
    mjd = _float_column(table, "mjd")
    zpt = _float_column(table, "zpt")
    flux = _float_column(table, "flux")
    flux_err = _float_column(table, "flux_err")
    _check_finite(mjd, "mjd")
    _check_finite(zpt, "zpt")
    bands = _normalized_bands(table)
    messages: list[str] = []

    finite_flux = np.isfinite(flux) & np.isfinite(flux_err)
    n_not_finite = int(np.count_nonzero(~finite_flux))
    if n_not_finite > 0:
        messages.append(f"dropped {n_not_finite} row(s) with a non-finite flux or flux_err")

    in_model_bands, dropped = split_by_model_bands(bands, model_lookup)
    if dropped:
        counts = ", ".join(f"{band} ({count})" for band, count in dropped.items())
        messages.append(f"dropped row(s) in bands the model does not have: {counts}")

    keep = finite_flux & in_model_bands
    if not keep.any():
        raise LightCurveError(
            f"No observation left in the model's bands ({', '.join(model_lookup)}) "
            "with a finite flux and flux_err"
        )
    scaled_flux, scaled_flux_err = scale_to_zeropoint(
        flux[keep], flux_err[keep], zpt[keep], target_zeropoint
    )
    if not (scaled_flux > 0).any():
        raise LightCurveError("No observation has a positive flux, so ParSNIP cannot scale it")

    kept_bands = [model_lookup[band] for band, kept in zip(bands, keep, strict=True) if kept]
    light_curve = Table(
        {"time": mjd[keep], "flux": scaled_flux, "fluxerr": scaled_flux_err, "band": kept_bands}
    )
    light_curve.meta = _parsnip_metadata(table.meta, predicts_redshift, default_object_id)
    return light_curve, messages


def observation_counts(light_curve: Table) -> tuple[int, int]:
    """Return the number of observations and of distinct bands in a prepared light curve.

    Parameters
    ----------
    light_curve : astropy.table.Table
        A light curve from `prepare_light_curve`.

    Returns
    -------
    n_observations, n_bands : int
    """
    return len(light_curve), len(set(light_curve["band"]))


def _check_columns(table: Table) -> None:
    """Fail if a required column is missing or the table has no rows."""
    missing = [name for name in REQUIRED_COLUMNS if name not in table.colnames]
    if missing:
        raise LightCurveError(
            f"Missing required column(s) {', '.join(missing)}; "
            f"required: {', '.join(REQUIRED_COLUMNS)}"
        )
    if len(table) == 0:
        raise LightCurveError("The light curve has no rows")


def _float_column(table: Table, name: str) -> np.ndarray:
    """Return a column as floats, with missing (masked) values as NaN."""
    try:
        values = np.ma.asarray(table[name], dtype=float)
    except (TypeError, ValueError) as error:
        raise LightCurveError(f"Column {name!r} is not numeric: {error}") from error
    return values.filled(np.nan)


def _check_finite(values: np.ndarray, name: str) -> None:
    """Fail if any value of a column is NaN or infinite."""
    n_bad = int(np.count_nonzero(~np.isfinite(values)))
    if n_bad > 0:
        raise LightCurveError(f"Column {name!r} has {n_bad} non-finite value(s)")


def _normalized_bands(table: Table) -> list[str]:
    """Normalize every band name, failing on the first one that is not a Roman filter."""
    normalized: list[str] = []
    for value in table["band"]:
        name = value.decode() if isinstance(value, bytes) else str(value)
        try:
            normalized.append(normalize_band(name))
        except ValueError as error:
            raise LightCurveError(str(error)) from error
    return normalized


def _parsnip_metadata(
    input_meta: dict[str, Any], predicts_redshift: bool, default_object_id: str
) -> dict[str, Any]:
    """Build the metadata ParSNIP reads: object id, Milky Way extinction and redshift keys."""
    name = input_meta.get("name")
    has_name = name is not None and str(name).strip() != ""
    meta: dict[str, Any] = {"object_id": str(name).strip() if has_name else default_object_id}

    if "mwebv" in input_meta:
        mwebv = _finite_float(input_meta["mwebv"], "mwebv")
        meta["mwebv"] = mwebv

    if predicts_redshift:
        # No redshift is assumed (the model predicts its own); see HOST_REDSHIFT_KEYS.
        meta["redshift"] = math.nan
        for key in HOST_REDSHIFT_KEYS:
            meta[key] = math.nan
    else:
        if "redshift_final" not in input_meta:
            raise LightCurveError(
                "The model needs a redshift (predict_redshift is false), "
                "but the metadata has no 'redshift_final'"
            )
        meta["redshift"] = _finite_float(input_meta["redshift_final"], "redshift_final")
    return meta


def _finite_float(value: Any, name: str) -> float:
    """Convert a metadata value to a finite float, or fail naming the key."""
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise LightCurveError(f"Metadata {name!r} is not a number: {value!r}") from error
    if not math.isfinite(number):
        raise LightCurveError(f"Metadata {name!r} is not finite: {value!r}")
    return number
