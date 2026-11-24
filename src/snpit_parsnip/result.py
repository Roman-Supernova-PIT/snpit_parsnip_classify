"""Build one classification result and write it as a JSON line or as text."""

import json
import math
from dataclasses import dataclass
from typing import Any

# Where a result's redshift comes from: predicted by ParSNIP, or given to the model.
REDSHIFT_PREDICTED = "predicted"
REDSHIFT_INPUT = "input"
REDSHIFT_SOURCES: tuple[str, ...] = (REDSHIFT_PREDICTED, REDSHIFT_INPUT)


class ResultError(ValueError):
    """A prediction that cannot be turned into a valid result."""


@dataclass(frozen=True)
class ArtifactProvenance:
    """The model and classifier that produced a result, as given and as loaded.

    Attributes
    ----------
    model, classifier : str
        Location of each artifact as the user gave it.
    model_sha256, classifier_sha256 : str
        SHA-256 (hex) of each file as loaded.
    """

    model: str
    model_sha256: str
    classifier: str
    classifier_sha256: str


def build_result(
    input_location: str,
    object_id: str,
    provenance: ArtifactProvenance,
    n_observations: int,
    n_bands: int,
    redshift: float,
    redshift_error: float | None,
    redshift_source: str,
    probabilities: dict[str, float],
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Assemble the result of one light curve, with its most probable class.

    Parameters
    ----------
    input_location : str
        The light curve's location as given.
    object_id : str
        The object's id.
    provenance : ArtifactProvenance
        The model and classifier used.
    n_observations, n_bands : int
        Rows and distinct bands that reached ParSNIP.
    redshift : float
        ParSNIP's predicted redshift, or the redshift given to a model that takes one.
    redshift_error : float or None
        Uncertainty of the predicted redshift; None for a redshift given to the model.
    redshift_source : str
        One of `REDSHIFT_SOURCES`: ``"predicted"`` or ``"input"``.
    probabilities : dict of str to float
        Probability of each class, in the classifier's order.
    warnings : list of str, optional
        Caveats that apply to this result; none by default.

    Returns
    -------
    dict
        The result, with JSON-ready values. A tie for the highest probability goes to the
        first class in the classifier's order.

    Raises
    ------
    ResultError
        If there are no probabilities, a probability or redshift value is not finite, or the
        redshift source is unknown.
    """
    if redshift_source not in REDSHIFT_SOURCES:
        raise ResultError(
            f"Unknown redshift source {redshift_source!r} for object {object_id!r}; "
            f"expected one of {', '.join(REDSHIFT_SOURCES)}"
        )
    if not probabilities:
        raise ResultError(f"No class probabilities for object {object_id!r}")
    clean_probabilities = {
        label: _finite(value, f"probability of {label!r}", object_id)
        for label, value in probabilities.items()
    }
    best_label = _most_probable(clean_probabilities)
    error = None if redshift_error is None else _finite(redshift_error, "redshift_error", object_id)
    return {
        "input": input_location,
        "object_id": object_id,
        "model": provenance.model,
        "model_sha256": provenance.model_sha256,
        "classifier": provenance.classifier,
        "classifier_sha256": provenance.classifier_sha256,
        "n_observations": int(n_observations),
        "n_bands": int(n_bands),
        "redshift": _finite(redshift, "redshift", object_id),
        "redshift_error": error,
        "redshift_source": redshift_source,
        "classification": best_label,
        "probability": clean_probabilities[best_label],
        "all_probabilities": clean_probabilities,
        "warnings": list(warnings or []),
    }


def to_json_line(result: dict[str, Any]) -> str:
    """Write a result as one line of JSON, without a trailing newline.

    Parameters
    ----------
    result : dict
        A result from `build_result`.

    Returns
    -------
    str
        Compact JSON on a single line.
    """
    return json.dumps(result, allow_nan=False)


def to_text(result: dict[str, Any]) -> str:
    """Write a result as ``key: value`` lines, then one indented line per class.

    Parameters
    ----------
    result : dict
        A result from `build_result`.

    Returns
    -------
    str
        The text block, without a trailing newline.
    """
    lines: list[str] = []
    for key, value in result.items():
        if key == "warnings":
            lines.append(f"{key}:" + ("" if value else " none"))
            lines.extend(f"  - {message}" for message in value)
        elif key == "all_probabilities":
            lines.append(f"{key}:")
            for label, probability in value.items():
                lines.append(f"  {label}: {probability}")
        else:
            shown = "null" if value is None else value
            lines.append(f"{key}: {shown}")
    return "\n".join(lines)


def _most_probable(probabilities: dict[str, float]) -> str:
    """Return the label with the highest probability; the first one wins a tie."""
    best_label = next(iter(probabilities))
    for label, probability in probabilities.items():
        if probability > probabilities[best_label]:
            best_label = label
    return best_label


def _finite(value: float, name: str, object_id: str) -> float:
    """Return a value as a plain float, or fail if it is NaN or infinite."""
    number = float(value)
    if not math.isfinite(number):
        raise ResultError(f"The {name} of object {object_id!r} is not finite: {number}")
    return number
