"""The classification engine: a ParSNIP model and its classifier, behind an interface."""

import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from astropy.table import Table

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


@dataclass(frozen=True)
class ModelSettings:
    """The model settings that preparing a light curve depends on.

    Attributes
    ----------
    bands : tuple of str
        The model's bands, in its own spelling.
    predicts_redshift : bool
        True if the model predicts the redshift; False if it takes one as input (for now
        always `snpit_parsnip.lightcurve.ASSUMED_REDSHIFT`).
    """

    bands: tuple[str, ...]
    predicts_redshift: bool


@dataclass(frozen=True)
class Prediction:
    """ParSNIP's output for one light curve.

    Attributes
    ----------
    redshift : float
        Predicted redshift, or the input redshift for a model that takes one (for now
        always the assumed redshift).
    redshift_error : float or None
        Uncertainty of the predicted redshift; None for an input redshift.
    probabilities : dict of str to float
        Probability of each class, in the classifier's order.
    """

    redshift: float
    redshift_error: float | None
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

        self.model = self._load_model(parsnip)
        self.classifier = self._load_classifier(parsnip)
        return settings_from_model(self.model.settings, self.model_path)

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
        results = predictions_by_object(
            predictions, classifications, class_names, self.model.settings["predict_redshift"]
        )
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
        If a setting is missing, or the model needs a host-galaxy photometric redshift as
        input (``predict_redshift`` and ``input_redshift`` both true), which is not supported.
    """
    missing = [key for key in ("bands", "predict_redshift") if key not in settings]
    if missing:
        raise EngineError(f"Model {model_path} has no setting(s) {', '.join(missing)}")
    predicts_redshift = bool(settings["predict_redshift"])
    needs_host_photoz = predicts_redshift and bool(settings.get("input_redshift", False))
    if needs_host_photoz:
        raise EngineError(
            f"Model {model_path} needs a host-galaxy photometric redshift as input "
            "(predict_redshift and input_redshift both true); this is not supported"
        )
    return ModelSettings(
        bands=tuple(str(band) for band in settings["bands"]),
        predicts_redshift=predicts_redshift,
    )


def predictions_by_object(
    predictions: Table, classifications: Table, class_names: list[str], predicts_redshift: bool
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
    predicts_redshift : bool
        True to report ``predicted_redshift`` and its error; False for the input ``redshift``.

    Returns
    -------
    dict of str to Prediction
        By object id.
    """
    redshifts: dict[str, tuple[float, float | None]] = {}
    for row in predictions:
        redshift_pair: tuple[float, float | None]
        if predicts_redshift:
            redshift_pair = (
                float(row["predicted_redshift"]),
                float(row["predicted_redshift_error"]),
            )
        else:
            redshift_pair = (float(row["redshift"]), None)
        redshifts[str(row["object_id"])] = redshift_pair

    results: dict[str, Prediction] = {}
    for row in classifications:
        object_id = str(row["object_id"])
        redshift, redshift_error = redshifts[object_id]
        probabilities = {name: float(row[name]) for name in class_names}
        results[object_id] = Prediction(redshift, redshift_error, probabilities)
    return results
