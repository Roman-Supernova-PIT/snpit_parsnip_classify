"""The classification engine: a ParSNIP model and its classifier, behind an interface."""

import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from astropy.table import Table

from snpit_parsnip.result import REDSHIFT_PREDICTED

MODEL_SUFFIX = ".pt"

# Errors that loading a pickled artifact can raise: an unreadable or truncated file, a pickle
# of the wrong objects, or classes that the installed libraries no longer have.
ARTIFACT_LOAD_ERRORS = (
    OSError,
    EOFError,
    RuntimeError,
    ValueError,
    KeyError,
    AttributeError,
    ModuleNotFoundError,
    pickle.UnpicklingError,
)
# Errors from ParSNIP's prediction or the classifier on prepared light curves: a model and a
# classifier that do not fit together, for example.
PREDICTION_ERRORS = (RuntimeError, ValueError, KeyError, IndexError)


class EngineError(RuntimeError):
    """A model or classifier that cannot be loaded or used."""


class RedshiftRequirement(Enum):
    """What a ParSNIP model needs to know about each light curve's redshift."""

    NONE = "none"  # predicts its own redshift
    REDSHIFT = "redshift"  # reads the redshift of each light curve
    HOST_PHOTOZ = "host_photoz"  # reads a host photometric redshift and its error, predicts z


# Requirements this version can serve; the others need a redshift input it does not have yet.
SUPPORTED_REDSHIFT_REQUIREMENTS: tuple[RedshiftRequirement, ...] = (RedshiftRequirement.NONE,)


@dataclass(frozen=True)
class ModelSettings:
    """The model settings that preparing a light curve depends on.

    Attributes
    ----------
    bands : tuple of str
        The model's bands, in its own spelling.
    redshift_requirement : RedshiftRequirement
        What the model needs to know about each light curve's redshift.
    """

    bands: tuple[str, ...]
    redshift_requirement: RedshiftRequirement


@dataclass(frozen=True)
class Prediction:
    """ParSNIP's output for one light curve.

    Attributes
    ----------
    redshift : float
        Redshift predicted by ParSNIP.
    redshift_error : float or None
        Uncertainty of the redshift; None for a redshift given to the model.
    redshift_source : str
        Where the redshift comes from: ``"predicted"`` (by ParSNIP) or ``"input"``.
    probabilities : dict of str to float
        Probability of each class, in the classifier's order.
    """

    redshift: float
    redshift_error: float | None
    redshift_source: str
    probabilities: dict[str, float]


class ClassifierEngine(ABC):
    """A model and a classifier: load once, then classify batches of light curves."""

    @abstractmethod
    def load(self) -> ModelSettings:
        """Load the model and the classifier and return the model's settings.

        Returns
        -------
        ModelSettings

        Raises
        ------
        EngineError
            If an artifact cannot be loaded or the model is not supported.
        """

    @abstractmethod
    def classify(self, light_curves: list[Table]) -> tuple[dict[str, Prediction], dict[str, str]]:
        """Classify prepared light curves, each with a unique ``object_id`` in its metadata.

        Parameters
        ----------
        light_curves : list of astropy.table.Table
            Light curves from `snpit_parsnip.lightcurve.prepare_light_curve`.

        Returns
        -------
        predictions : dict of str to Prediction
            By object id, for each light curve that was classified.
        failures : dict of str to str
            By object id, the reason each other light curve could not be classified.

        Raises
        ------
        EngineError
            If the model or the classifier fails on the batch as a whole.
        """


class ParsnipEngine(ClassifierEngine):
    """A ParSNIP model (``.pt``) and a trained ``parsnip.Classifier`` (pickle).

    Loading either file runs code from it (pickle): use only trusted artifacts.

    Parameters
    ----------
    model_path : pathlib.Path
        Local path of the model; it must end in ``.pt``.
    classifier_path : pathlib.Path
        Local path of the classifier.
    threads : int, optional
        Number of PyTorch threads, by default 1.
    """

    def __init__(self, model_path: Path, classifier_path: Path, threads: int = 1) -> None:
        if threads < 1:
            raise ValueError(f"threads must be at least 1, got {threads}")
        self.model_path = model_path
        self.classifier_path = classifier_path
        self.threads = threads
        self.model: Any = None
        self.classifier: Any = None

    def load(self) -> ModelSettings:
        """Load the model and the classifier and return the model's settings."""
        # parsnip imports PyTorch, which is slow: import it only when an engine is loaded.
        import parsnip

        model = self._load_model(parsnip)
        # Check the model before unpickling the classifier, and keep neither if either fails, so
        # a rejected model can never be used by classify().
        settings = settings_from_model(model.settings, self.model_path)
        classifier = self._load_classifier(parsnip)
        self.model = model
        self.classifier = classifier
        return settings

    def classify(self, light_curves: list[Table]) -> tuple[dict[str, Prediction], dict[str, str]]:
        """Classify prepared light curves (see `ClassifierEngine.classify`)."""
        if self.model is None or self.classifier is None:
            raise EngineError("The engine is not loaded: call load() first")
        import lcdata
        import parsnip

        preprocessed: list[Table] = []
        failures: dict[str, str] = {}
        for light_curve in light_curves:
            object_id = str(light_curve.meta["object_id"])
            try:
                ready = parsnip.preprocess_light_curve(light_curve, self.model.settings)
                preprocessed.append(ready)
            except ValueError as error:
                failures[object_id] = f"ParSNIP cannot use this light curve: {error}"
        if not preprocessed:
            return {}, failures

        try:
            dataset = lcdata.from_light_curves(preprocessed)
            predictions = self.model.predict_dataset(dataset)
            classifications = self.classifier.classify(predictions)
        except PREDICTION_ERRORS as error:
            raise EngineError(
                f"Classifying with model {self.model_path} and classifier "
                f"{self.classifier_path} failed: {error!r}"
            ) from error

        class_names = [str(name) for name in self.classifier.class_names]
        results = predictions_by_object(predictions, classifications, class_names)
        return results, failures

    def _load_model(self, parsnip: Any) -> Any:
        """Load the ParSNIP model file."""
        # parsnip.load_model reads a name without a "." as one of its built-in models.
        if self.model_path.suffix != MODEL_SUFFIX:
            raise EngineError(f"The model must be a {MODEL_SUFFIX} file, got {self.model_path}")
        try:
            return parsnip.load_model(str(self.model_path), device="cpu", threads=self.threads)
        except ARTIFACT_LOAD_ERRORS as error:
            raise EngineError(f"Cannot load the model {self.model_path}: {error!r}") from error

    def _load_classifier(self, parsnip: Any) -> Any:
        """Load the pickled parsnip.Classifier."""
        try:
            classifier = parsnip.Classifier.load(str(self.classifier_path))
        except ARTIFACT_LOAD_ERRORS as error:
            raise EngineError(
                f"Cannot load the classifier {self.classifier_path}: {error!r}"
            ) from error
        if not isinstance(classifier, parsnip.Classifier):
            raise EngineError(
                f"{self.classifier_path} holds a {type(classifier).__name__}, "
                "not a parsnip.Classifier"
            )
        return classifier


def settings_from_model(settings: dict[str, Any], model_path: Path) -> ModelSettings:
    """Read and check the settings this package needs from a ParSNIP model's settings.

    Parameters
    ----------
    settings : dict
        The model's ``settings``.
    model_path : pathlib.Path
        The model file, for error messages.

    Returns
    -------
    ModelSettings

    Raises
    ------
    EngineError
        If a setting is missing, or the model needs a redshift input (any requirement other
        than `RedshiftRequirement.NONE`), which this version cannot provide.
    """
    missing = [key for key in ("bands", "predict_redshift") if key not in settings]
    if missing:
        raise EngineError(f"Model {model_path} has no setting(s) {', '.join(missing)}")
    requirement = redshift_requirement(settings)
    check_redshift_requirement(requirement, str(model_path))
    return ModelSettings(
        bands=tuple(str(band) for band in settings["bands"]),
        redshift_requirement=requirement,
    )


def check_redshift_requirement(requirement: RedshiftRequirement, model: str) -> None:
    """Fail if this version cannot give a model the redshift input it needs.

    Parameters
    ----------
    requirement : RedshiftRequirement
        The model's requirement.
    model : str
        The model, for the error message.

    Raises
    ------
    EngineError
        If the requirement is not in `SUPPORTED_REDSHIFT_REQUIREMENTS`.
    """
    if requirement not in SUPPORTED_REDSHIFT_REQUIREMENTS:
        raise EngineError(
            f"Model {model} needs a redshift input for every light curve (redshift "
            f"requirement {requirement.value!r}); only models that predict their own redshift "
            "are supported"
        )


def redshift_requirement(settings: dict[str, Any]) -> RedshiftRequirement:
    """Return what a model needs to know about each light curve's redshift.

    ParSNIP reads the redshift of every light curve unless ``predict_redshift`` is set; with
    both ``predict_redshift`` and ``input_redshift`` set, it reads a host photometric redshift
    and its error instead.

    Parameters
    ----------
    settings : dict
        The model's ``settings``, with at least ``predict_redshift``.

    Returns
    -------
    RedshiftRequirement
    """
    predicts_redshift = bool(settings["predict_redshift"])
    inputs_redshift = bool(settings.get("input_redshift", False))
    if not predicts_redshift:
        return RedshiftRequirement.REDSHIFT
    if inputs_redshift:
        return RedshiftRequirement.HOST_PHOTOZ
    return RedshiftRequirement.NONE


def predictions_by_object(
    predictions: Table, classifications: Table, class_names: list[str]
) -> dict[str, Prediction]:
    """Combine ParSNIP's prediction table and the classifier's table into one result per object.

    Parameters
    ----------
    predictions : astropy.table.Table
        From ``ParsnipModel.predict_dataset``: ``object_id`` and the redshift columns.
    classifications : astropy.table.Table
        From ``Classifier.classify``: ``object_id`` and one probability column per class.
    class_names : list of str
        The classifier's classes, in its order.

    Returns
    -------
    dict of str to Prediction
        By object id.
    """
    # Only models that predict their own redshift are loaded (see settings_from_model).
    redshifts: dict[str, tuple[float, float]] = {}
    for row in predictions:
        redshifts[str(row["object_id"])] = (
            float(row["predicted_redshift"]),
            float(row["predicted_redshift_error"]),
        )

    results: dict[str, Prediction] = {}
    for row in classifications:
        object_id = str(row["object_id"])
        redshift, redshift_error = redshifts[object_id]
        probabilities = {name: float(row[name]) for name in class_names}
        results[object_id] = Prediction(redshift, redshift_error, REDSHIFT_PREDICTED, probabilities)
    return results
