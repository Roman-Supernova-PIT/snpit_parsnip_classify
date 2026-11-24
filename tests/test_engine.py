import sys
import types
from pathlib import Path

import pytest
from astropy.table import Table

from snpit_parsnip.engine import (
    EngineError,
    ModelSettings,
    ParsnipEngine,
    Prediction,
    RedshiftRequirement,
    predictions_by_object,
    redshift_requirement,
    settings_from_model,
)
from snpit_parsnip.result import REDSHIFT_PREDICTED

MODEL = Path("model.pt")


def test_settings_are_read_from_the_model():
    settings = settings_from_model(
        {"bands": ["f062", "f106"], "zeropoint": 25, "predict_redshift": True, "input_redshift": 0},
        MODEL,
    )
    assert settings == ModelSettings(
        bands=("f062", "f106"), redshift_requirement=RedshiftRequirement.NONE
    )


@pytest.mark.parametrize(
    ("predict", "inputs", "expected"),
    [
        (True, False, RedshiftRequirement.NONE),
        (False, True, RedshiftRequirement.REDSHIFT),
        (False, False, RedshiftRequirement.REDSHIFT),
        (True, True, RedshiftRequirement.HOST_PHOTOZ),
    ],
)
def test_the_redshift_requirement_follows_the_two_settings(predict, inputs, expected):
    settings = {"predict_redshift": predict, "input_redshift": inputs}
    assert redshift_requirement(settings) is expected


def test_a_model_without_an_input_redshift_setting_needs_none_if_it_predicts():
    assert redshift_requirement({"predict_redshift": True}) is RedshiftRequirement.NONE


def test_missing_settings_are_reported():
    with pytest.raises(EngineError, match="no setting.*predict_redshift"):
        settings_from_model({"bands": ["f106"]}, MODEL)


@pytest.mark.parametrize(
    ("settings", "requirement"),
    [
        ({"predict_redshift": False, "input_redshift": True}, "redshift"),
        ({"predict_redshift": False}, "redshift"),
        ({"predict_redshift": True, "input_redshift": True}, "host_photoz"),
    ],
)
def test_a_model_needing_a_redshift_input_is_rejected(settings, requirement):
    with pytest.raises(EngineError, match=f"redshift requirement '{requirement}'"):
        settings_from_model({"bands": ["f106"], "zeropoint": 25.0, **settings}, MODEL)


def make_tables(object_ids, redshift_columns):
    predictions = Table({"object_id": object_ids, **redshift_columns})
    classifications = Table(
        {"object_id": list(reversed(object_ids)), "SN1a": [0.9, 0.2], "KN": [0.1, 0.8]}
    )
    return predictions, classifications


def test_predictions_are_matched_to_classifications_by_object_id():
    predictions, classifications = make_tables(
        ["a", "b"],
        {"predicted_redshift": [1.0, 2.0], "predicted_redshift_error": [0.1, 0.2]},
    )
    results = predictions_by_object(predictions, classifications, ["SN1a", "KN"])
    # The classification table lists "b" first; each object keeps its own values.
    assert results == {
        "a": Prediction(1.0, 0.1, REDSHIFT_PREDICTED, {"SN1a": 0.2, "KN": 0.8}),
        "b": Prediction(2.0, 0.2, REDSHIFT_PREDICTED, {"SN1a": 0.9, "KN": 0.1}),
    }


def test_probabilities_follow_the_class_name_order():
    predictions, classifications = make_tables(
        ["a", "b"],
        {"predicted_redshift": [1.0, 2.0], "predicted_redshift_error": [0.1, 0.2]},
    )
    results = predictions_by_object(predictions, classifications, ["KN", "SN1a"])
    assert list(results["a"].probabilities) == ["KN", "SN1a"]


def make_engine_with(monkeypatch, model_settings):
    """A ParsnipEngine whose artifact loaders return stand-ins; records classifier loads."""
    # load() imports parsnip; a stand-in module keeps PyTorch out of the unit tests.
    monkeypatch.setitem(sys.modules, "parsnip", types.ModuleType("parsnip"))
    engine = ParsnipEngine(MODEL, Path("c.pkl"))
    classifier_loads = []
    monkeypatch.setattr(
        engine, "_load_model", lambda parsnip: types.SimpleNamespace(settings=model_settings)
    )
    monkeypatch.setattr(
        engine, "_load_classifier", lambda parsnip: classifier_loads.append(1) or object()
    )
    return engine, classifier_loads


def test_a_rejected_model_is_not_kept_and_its_classifier_is_not_loaded(monkeypatch):
    engine, classifier_loads = make_engine_with(
        monkeypatch, {"bands": ["f106"], "predict_redshift": False}
    )
    with pytest.raises(EngineError, match="redshift requirement 'redshift'"):
        engine.load()
    assert engine.model is None
    assert engine.classifier is None
    assert classifier_loads == []
    with pytest.raises(EngineError, match="not loaded"):
        engine.classify([])


def test_a_supported_model_is_kept_with_its_classifier(monkeypatch):
    engine, classifier_loads = make_engine_with(
        monkeypatch, {"bands": ["f106"], "predict_redshift": True}
    )
    settings = engine.load()
    assert settings.redshift_requirement is RedshiftRequirement.NONE
    assert engine.model is not None
    assert classifier_loads == [1]


def test_threads_must_be_positive():
    with pytest.raises(ValueError, match="threads must be at least 1"):
        ParsnipEngine(MODEL, Path("c.pkl"), threads=0)


def test_classify_before_load_is_refused():
    with pytest.raises(EngineError, match="not loaded"):
        ParsnipEngine(MODEL, Path("c.pkl")).classify([])


def test_a_model_file_without_the_pt_suffix_is_refused(tmp_path):
    model = tmp_path / "model"
    model.write_bytes(b"")
    with pytest.raises(EngineError, match=r"must be a \.pt file"):
        ParsnipEngine(model, tmp_path / "c.pkl").load()


def test_an_unreadable_model_is_reported(tmp_path):
    model = tmp_path / "broken.pt"
    model.write_bytes(b"not a torch file")
    with pytest.raises(EngineError, match="Cannot load the model"):
        ParsnipEngine(model, tmp_path / "c.pkl").load()
