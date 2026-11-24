import json

import numpy as np
import pytest

from snpit_parsnip.result import (
    ArtifactProvenance,
    ResultError,
    build_result,
    to_json_line,
    to_text,
)

PROVENANCE = ArtifactProvenance(
    model="models/m.pt", model_sha256="aa", classifier="models/c.pkl", classifier_sha256="bb"
)


def make_result(**overrides):
    arguments = {
        "input_location": "lc/1004163.parquet",
        "object_id": "1004163",
        "provenance": PROVENANCE,
        "n_observations": 140,
        "n_bands": 4,
        "redshift": 2.25,
        "redshift_error": 0.5,
        "redshift_source": "predicted",
        "probabilities": {"91bg": 0.01, "SN1a": 0.85, "CCSN": 0.14},
    }
    arguments.update(overrides)
    return build_result(**arguments)


def test_result_has_every_field_in_the_documented_order():
    result = make_result()
    assert list(result) == [
        "input",
        "object_id",
        "model",
        "model_sha256",
        "classifier",
        "classifier_sha256",
        "n_observations",
        "n_bands",
        "redshift",
        "redshift_error",
        "redshift_source",
        "classification",
        "probability",
        "all_probabilities",
        "warnings",
    ]
    assert result["model"] == "models/m.pt"
    assert result["classifier_sha256"] == "bb"
    assert result["redshift"] == 2.25


def test_classification_is_the_most_probable_label():
    result = make_result()
    assert result["classification"] == "SN1a"
    assert result["probability"] == 0.85


def test_a_tie_goes_to_the_first_label_in_classifier_order():
    result = make_result(probabilities={"KN": 0.4, "SN1a": 0.4, "TDE": 0.2})
    assert result["classification"] == "KN"


def test_probabilities_keep_the_classifier_order():
    result = make_result(probabilities={"pisn": 0.1, "91bg": 0.9})
    assert list(result["all_probabilities"]) == ["pisn", "91bg"]


def test_numpy_values_become_plain_python_numbers():
    result = make_result(
        n_observations=np.int64(3),
        redshift=np.float32(1.5),
        probabilities={"SN1a": np.float64(1.0)},
    )
    assert type(result["n_observations"]) is int
    assert type(result["redshift"]) is float
    assert type(result["all_probabilities"]["SN1a"]) is float


def test_an_input_redshift_has_no_error():
    result = make_result(redshift_error=None, redshift_source="input")
    assert result["redshift_error"] is None
    assert result["redshift_source"] == "input"


def test_an_unknown_redshift_source_is_rejected():
    with pytest.raises(ResultError, match="Unknown redshift source 'assumed'"):
        make_result(redshift_source="assumed")


def test_no_probabilities_is_rejected():
    with pytest.raises(ResultError, match="No class probabilities"):
        make_result(probabilities={})


@pytest.mark.parametrize(
    ("overrides", "name"),
    [
        ({"probabilities": {"SN1a": float("nan")}}, "probability of 'SN1a'"),
        ({"redshift": float("inf")}, "redshift"),
        ({"redshift_error": float("nan")}, "redshift_error"),
    ],
)
def test_a_non_finite_value_is_rejected(overrides, name):
    with pytest.raises(ResultError, match=f"The {name} of object '1004163' is not finite"):
        make_result(**overrides)


def test_json_line_is_one_line_that_round_trips():
    result = make_result()
    line = to_json_line(result)
    assert "\n" not in line
    assert json.loads(line) == result


def test_json_line_writes_null_for_a_missing_redshift_error():
    assert '"redshift_error": null' in to_json_line(make_result(redshift_error=None))


def test_text_lists_fields_then_indented_probabilities():
    text = to_text(make_result(redshift_error=None))
    lines = text.splitlines()
    assert lines[0] == "input: lc/1004163.parquet"
    assert "redshift_error: null" in lines
    assert "classification: SN1a" in lines
    assert lines[-5:-1] == ["all_probabilities:", "  91bg: 0.01", "  SN1a: 0.85", "  CCSN: 0.14"]
    assert lines[-1] == "warnings: none"
    assert not text.endswith("\n")


def test_warnings_default_to_an_empty_list():
    assert make_result()["warnings"] == []


def test_warnings_are_carried_and_listed_in_text():
    result = make_result(warnings=["redshift fixed"])
    assert result["warnings"] == ["redshift fixed"]
    assert json.loads(to_json_line(result))["warnings"] == ["redshift fixed"]
    assert to_text(result).splitlines()[-2:] == ["warnings:", "  - redshift fixed"]
