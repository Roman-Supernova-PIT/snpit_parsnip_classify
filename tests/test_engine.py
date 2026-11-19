from pathlib import Path

import pytest
from astropy.table import Table

from snpit_parsnip.engine import (
    EngineError,
    ModelSettings,
    ParsnipEngine,
    Prediction,
    predictions_by_object,
    settings_from_model,
)

MODEL = Path("model.pt")


def test_settings_are_read_from_the_model():
    settings = settings_from_model(
        {"bands": ["f062", "f106"], "zeropoint": 25, "predict_redshift": True, "input_redshift": 0},
        MODEL,
    )
    assert settings == ModelSettings(bands=("f062", "f106"), predicts_redshift=True)


def test_a_model_without_input_redshift_setting_is_accepted():
    settings = settings_from_model(
        {"bands": ["f106"], "zeropoint": 27.5, "predict_redshift": False}, MODEL
    )
    assert settings.predicts_redshift is False


def test_missing_settings_are_reported():
    with pytest.raises(EngineError, match="no setting.*predict_redshift"):
        settings_from_model({"bands": ["f106"]}, MODEL)


def test_a_model_needing_a_host_photoz_is_rejected():
    with pytest.raises(EngineError, match="host-galaxy photometric redshift"):
        settings_from_model(
            {
                "bands": ["f106"],
                "zeropoint": 25.0,
                "predict_redshift": True,
                "input_redshift": True,
            },
            MODEL,
        )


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
    results = predictions_by_object(predictions, classifications, ["SN1a", "KN"], True)
    # The classification table lists "b" first; each object keeps its own values.
    assert results == {
        "a": Prediction(1.0, 0.1, {"SN1a": 0.2, "KN": 0.8}),
        "b": Prediction(2.0, 0.2, {"SN1a": 0.9, "KN": 0.1}),
    }


def test_probabilities_follow_the_class_name_order():
    predictions, classifications = make_tables(
        ["a", "b"],
        {"predicted_redshift": [1.0, 2.0], "predicted_redshift_error": [0.1, 0.2]},
    )
    results = predictions_by_object(predictions, classifications, ["KN", "SN1a"], True)
    assert list(results["a"].probabilities) == ["KN", "SN1a"]


def test_a_model_with_input_redshift_reports_it_without_error():
    predictions, classifications = make_tables(["a", "b"], {"redshift": [0.5, 0.7]})
    results = predictions_by_object(predictions, classifications, ["SN1a", "KN"], False)
    assert results["b"].redshift == 0.7
    assert results["b"].redshift_error is None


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
