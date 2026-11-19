"""Classify light curves: fetch the artifacts, load the engine once, classify every file."""

import logging
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from astropy.table import Table

from snpit_parsnip.bands import model_band_lookup
from snpit_parsnip.engine import ClassifierEngine, ModelSettings, ParsnipEngine, Prediction
from snpit_parsnip.fetch import FetchError, Fetchers, default_fetchers, sha256_of
from snpit_parsnip.lightcurve import (
    ASSUMED_REDSHIFT_WARNING,
    LightCurveError,
    observation_counts,
    prepare_light_curve,
)
from snpit_parsnip.result import ArtifactProvenance, ResultError, build_result
from snpit_parsnip.uris import LocationError, file_name, parse_location

logger = logging.getLogger("snpit_parsnip")

# Builds an engine from the local model and classifier paths (replaced by a fake in tests).
type EngineFactory = Callable[[Path, Path], ClassifierEngine]


class ClassificationError(RuntimeError):
    """A light curve that could not be classified."""


class _ReadError(OSError):
    """A light-curve file that cannot be read as a table."""


@dataclass(frozen=True)
class _PreparedInput:
    """One input file, ready for the engine."""

    index: int
    location: str
    object_id: str
    light_curve: Table


def classify_batch(
    light_curve_paths: list[str], model_path: str, classifier_path: str
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """Classify several light curves with one model and classifier.

    The artifacts are fetched and loaded once. A light curve that cannot be classified is
    set aside with its reason; the others are still classified.

    Parameters
    ----------
    light_curve_paths : list of str
        Light-curve Parquet files, local paths or ``s3://`` URIs, one object per file.
    model_path : str
        ParSNIP model (``.pt``): local path, ``s3://`` or ``hf://owner/repo/file[@revision]``.
    classifier_path : str
        ParSNIP classifier (pickle), same kinds of location.

    Returns
    -------
    results : list of dict
        One result per classified light curve, in input order.
    failures : list of (str, str)
        The input and the reason, for each light curve that was not classified, in input
        order.

    Raises
    ------
    LocationError, FetchError, EngineError
        If the model or the classifier cannot be found, fetched or loaded, or the engine
        fails on the batch as a whole.
    """
    with tempfile.TemporaryDirectory(prefix="snpit_parsnip_") as download_dir:
        fetchers = default_fetchers(Path(download_dir))
        engine, settings, provenance = load_engine(
            model_path, classifier_path, fetchers, ParsnipEngine
        )
        return run_batch(light_curve_paths, engine, settings, provenance, fetchers)


def classify(light_curve_path: str, model_path: str, classifier_path: str) -> dict[str, Any]:
    """Classify one light curve.

    Parameters
    ----------
    light_curve_path : str
        Light-curve Parquet file, local path or ``s3://`` URI.
    model_path, classifier_path : str
        As in `classify_batch`.

    Returns
    -------
    dict
        The result.

    Raises
    ------
    ClassificationError
        If the light curve cannot be classified.
    LocationError, FetchError, EngineError
        As in `classify_batch`.
    """
    results, failures = classify_batch([light_curve_path], model_path, classifier_path)
    if failures:
        location, reason = failures[0]
        raise ClassificationError(f"{location}: {reason}")
    return results[0]


def load_engine(
    model_path: str, classifier_path: str, fetchers: Fetchers, make_engine: EngineFactory
) -> tuple[ClassifierEngine, ModelSettings, ArtifactProvenance]:
    """Fetch and hash the two artifacts, then build and load the engine.

    Parameters
    ----------
    model_path, classifier_path : str
        Locations as given by the user.
    fetchers : Fetchers
        How to fetch each kind of location.
    make_engine : callable
        Builds an engine from the local model and classifier paths.

    Returns
    -------
    engine : ClassifierEngine
        The loaded engine.
    settings : ModelSettings
        The model's settings.
    provenance : ArtifactProvenance
        The artifacts as given, with the SHA-256 of each file as loaded.
    """
    local_model = fetchers.fetch(parse_location(model_path))
    local_classifier = fetchers.fetch(parse_location(classifier_path))
    provenance = ArtifactProvenance(
        model=model_path,
        model_sha256=sha256_of(local_model),
        classifier=classifier_path,
        classifier_sha256=sha256_of(local_classifier),
    )
    engine = make_engine(local_model, local_classifier)
    settings = engine.load()
    return engine, settings, provenance


def run_batch(
    light_curve_paths: list[str],
    engine: ClassifierEngine,
    settings: ModelSettings,
    provenance: ArtifactProvenance,
    fetchers: Fetchers,
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """Prepare every light curve, classify them in one batch and build the results.

    Parameters
    ----------
    light_curve_paths : list of str
        Light-curve locations as given.
    engine : ClassifierEngine
        A loaded engine.
    settings : ModelSettings
        The engine's model settings.
    provenance : ArtifactProvenance
        The artifacts, for each result.
    fetchers : Fetchers
        How to fetch each light curve.

    Returns
    -------
    results, failures
        As in `classify_batch`.
    """
    model_lookup = model_band_lookup(list(settings.bands))
    result_warnings: list[str] = []
    if not settings.predicts_redshift:
        # TEMPORARY: see snpit_parsnip.lightcurve.ASSUMED_REDSHIFT.
        logger.warning("%s", ASSUMED_REDSHIFT_WARNING)
        result_warnings.append(ASSUMED_REDSHIFT_WARNING)
    prepared: list[_PreparedInput] = []
    failures: dict[int, str] = {}
    for index, location in enumerate(light_curve_paths):
        try:
            prepared.append(_prepare_input(index, location, settings, model_lookup, fetchers))
        except (LocationError, FetchError, LightCurveError, _ReadError) as error:
            failures[index] = str(error)

    predictions, engine_failures = engine.classify([item.light_curve for item in prepared])

    results: dict[int, dict[str, Any]] = {}
    for item in prepared:
        internal_id = _internal_id(item.index)
        if internal_id in engine_failures:
            failures[item.index] = engine_failures[internal_id]
        elif internal_id not in predictions:
            failures[item.index] = "The engine returned no prediction for this light curve"
        else:
            try:
                results[item.index] = _result_for(
                    item, predictions[internal_id], provenance, result_warnings
                )
            except ResultError as error:
                failures[item.index] = str(error)

    ordered_results = [results[index] for index in sorted(results)]
    ordered_failures = [(light_curve_paths[index], failures[index]) for index in sorted(failures)]
    return ordered_results, ordered_failures


def _prepare_input(
    index: int,
    location: str,
    settings: ModelSettings,
    model_lookup: dict[str, str],
    fetchers: Fetchers,
) -> _PreparedInput:
    """Fetch, read and prepare one light curve, logging any dropped rows."""
    parsed = parse_location(location)
    local_path = fetchers.fetch(parsed)
    table = _read_table(local_path, location)
    light_curve, messages = prepare_light_curve(
        table,
        model_lookup,
        settings.predicts_redshift,
        default_object_id=Path(file_name(parsed)).stem,
    )
    for message in messages:
        logger.warning("%s: %s", location, message)
    object_id = str(light_curve.meta["object_id"])
    # lcdata needs unique object ids in one batch, and two files may name the same object.
    light_curve.meta["object_id"] = _internal_id(index)
    return _PreparedInput(index, location, object_id, light_curve)


def _read_table(local_path: Path, location: str) -> Table:
    """Read a Parquet light curve with its metadata."""
    try:
        return Table.read(local_path, format="parquet")
    except (OSError, ValueError) as error:
        raise _ReadError(f"Cannot read {location} as a Parquet table: {error}") from error


def _internal_id(index: int) -> str:
    """The object id used inside one batch: the input's position."""
    return f"input-{index}"


def _result_for(
    item: _PreparedInput,
    prediction: Prediction,
    provenance: ArtifactProvenance,
    warnings: list[str],
) -> dict[str, Any]:
    """Build the result of one classified light curve."""
    n_observations, n_bands = observation_counts(item.light_curve)
    return build_result(
        input_location=item.location,
        object_id=item.object_id,
        provenance=provenance,
        n_observations=n_observations,
        n_bands=n_bands,
        redshift=prediction.redshift,
        redshift_error=prediction.redshift_error,
        probabilities=prediction.probabilities,
        warnings=warnings,
    )
