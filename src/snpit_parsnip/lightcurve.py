"""Turn an input light-curve table into the light curve that ParSNIP reads."""

import math
from typing import Any

import numpy as np
from astropy.table import Table

from snpit_parsnip.bands import normalize_band, split_by_model_bands

REQUIRED_COLUMNS: tuple[str, ...] = ("mjd", "band", "flux", "flux_err")

# TEMPORARY. The only classifier available was trained on a model that takes the redshift as
# input, and the pipeline has no redshift for a transient, so every light curve given to such a
# model is placed at this redshift. Classifications of objects far from it are unreliable.
# Remove once a model that predicts its own redshift has a matching classifier.
ASSUMED_REDSHIFT: float = 1.0

# Milky Way E(B-V) sent to ParSNIP for every light curve, whatever the file's ``mwebv``. The
# available model and classifier were trained without a Milky Way correction (mwebv = 0), so
# the features match training only with 0. Open question: a new model may be trained with it.
MWEBV: float = 0.0
ASSUMED_REDSHIFT_WARNING: str = (
    f"redshift fixed at z={ASSUMED_REDSHIFT} for every light curve (temporary placeholder: the "
    "model needs an input redshift and none is available); classifications of objects far "
    f"from z={ASSUMED_REDSHIFT} are unreliable"
)

# ParSNIP reads these host-galaxy keys from every light curve of a model that predicts its own
# redshift. They feed only its training loss, or an encoder input when `input_redshift` is also
# set, which this package does not support.
HOST_REDSHIFT_KEYS: tuple[str, ...] = ("hostgal_specz", "hostgal_photoz", "hostgal_photoz_err")


class LightCurveError(ValueError):
    """A light curve that cannot be classified."""


def prepare_light_curve(
    table: Table,
    model_lookup: dict[str, str],
    predicts_redshift: bool,
    default_object_id: str,
) -> tuple[Table, list[str]]:
    """Validate an input table and build the light curve ParSNIP reads.

    The result has the columns ``time``, ``flux``, ``fluxerr`` and ``band`` (the model's
    spelling), with ``flux`` and ``flux_err`` passed on unchanged, and the metadata ParSNIP
    needs. The flux is already on the scale the model was trained on (SNANA ``FLUXCAL``); a
    ``zpt`` column, each exposure's instrumental zero point, is ignored.

    Parameters
    ----------
    table : astropy.table.Table
        One object's observations: ``mjd``, ``band``, ``flux``, ``flux_err``, and optional
        metadata ``name``. A ``mwebv`` in the metadata is ignored (see `MWEBV`).
    model_lookup : dict of str to str
        The model's bands, from `snpit_parsnip.bands.model_band_lookup`.
    predicts_redshift : bool
        The model's ``predict_redshift`` setting. If False, the redshift is set to
        `ASSUMED_REDSHIFT` (temporary; any redshift in the metadata is ignored).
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
        If a required column is missing, the table is empty, ``mjd`` is not finite, a band
        is not a Roman filter, no row is left in the model's bands, or no flux is positive.
    """
    _check_columns(table)
    mjd = _float_column(table, "mjd")
    flux = _float_column(table, "flux")
    flux_err = _float_column(table, "flux_err")
    _check_finite(mjd, "mjd")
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
    if not (flux[keep] > 0).any():
        raise LightCurveError("No observation has a positive flux, so ParSNIP cannot scale it")

    kept_bands = [model_lookup[band] for band, kept in zip(bands, keep, strict=True) if kept]
    light_curve = Table(
        {"time": mjd[keep], "flux": flux[keep], "fluxerr": flux_err[keep], "band": kept_bands}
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
    """Build the metadata ParSNIP reads: object id, Milky Way E(B-V) and the redshift keys."""
    name = input_meta.get("name")
    has_name = name is not None and str(name).strip() != ""
    meta: dict[str, Any] = {"object_id": str(name).strip() if has_name else default_object_id}

    # Fixed for every light curve to match training; see MWEBV.
    meta["mwebv"] = MWEBV

    if predicts_redshift:
        # No redshift is assumed (the model predicts its own); see HOST_REDSHIFT_KEYS.
        meta["redshift"] = math.nan
        for key in HOST_REDSHIFT_KEYS:
            meta[key] = math.nan
    else:
        # TEMPORARY: see ASSUMED_REDSHIFT. The caller warns once per batch.
        meta["redshift"] = ASSUMED_REDSHIFT
    return meta
