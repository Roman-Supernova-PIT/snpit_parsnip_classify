"""Integration tests: the real ParSNIP model and classifier on the reference light curves.

Slow, and skipped unless three environment variables name local files:

- ``SNPIT_PARSNIP_TEST_MODEL``: a ParSNIP model (``.pt``)
- ``SNPIT_PARSNIP_TEST_CLASSIFIER``: its classifier (pickle)
- ``SNPIT_PARSNIP_TEST_DATA``: a folder of reference light curves, including ``1004163.parquet``

Run them with ``pytest -m integration``. They check that every input gives a valid result, not
which class comes out: that depends on the model, which will change.
"""

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from snpit_parsnip import cli
from snpit_parsnip.classify import classify_batch
from snpit_parsnip.lightcurve import ASSUMED_REDSHIFT_WARNING

ENV_VARIABLES = (
    "SNPIT_PARSNIP_TEST_MODEL",
    "SNPIT_PARSNIP_TEST_CLASSIFIER",
    "SNPIT_PARSNIP_TEST_DATA",
)
MISSING = [name for name in ENV_VARIABLES if not os.environ.get(name)]
REFERENCE_OBJECT = "1004163"
MODEL_BANDS = ("F062", "F087", "F106", "F129", "F158", "F184")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(bool(MISSING), reason=f"set {', '.join(MISSING)} to run"),
]


@pytest.fixture(scope="module")
def artifacts() -> tuple[str, str]:
    return os.environ["SNPIT_PARSNIP_TEST_MODEL"], os.environ["SNPIT_PARSNIP_TEST_CLASSIFIER"]


@pytest.fixture(scope="module")
def reference_files() -> list[Path]:
    files = sorted(Path(os.environ["SNPIT_PARSNIP_TEST_DATA"]).glob("*.parquet"))
    assert REFERENCE_OBJECT in [path.stem for path in files]
    return files


@pytest.fixture(scope="module")
def reference_table(reference_files) -> Table:
    [path] = [path for path in reference_files if path.stem == REFERENCE_OBJECT]
    return Table.read(path, format="parquet")


@pytest.fixture(scope="module")
def subsets(reference_table, tmp_path_factory) -> dict[str, Path]:
    """The reference object cut to its first epoch and to a single row."""
    folder = tmp_path_factory.mktemp("subsets")
    mjd = np.asarray(reference_table["mjd"], dtype=float)
    first_epoch = reference_table[mjd < mjd.min() + 1.0]
    in_model_bands = np.isin(np.asarray(reference_table["band"], dtype=str), MODEL_BANDS)
    flux = np.where(in_model_bands, np.asarray(reference_table["flux"], dtype=float), -np.inf)
    single_row = reference_table[[int(np.argmax(flux))]]
    paths = {}
    for name, table in (("first_epoch", first_epoch), ("single_row", single_row)):
        paths[name] = folder / f"{REFERENCE_OBJECT}_{name}.parquet"
        table.write(paths[name], format="parquet")
    return paths


@pytest.fixture(scope="module")
def batch(artifacts, reference_files, subsets):
    """One batch: every reference file, then the two subsets."""
    inputs = [str(path) for path in reference_files] + [
        str(subsets["first_epoch"]),
        str(subsets["single_row"]),
    ]
    results, failures = classify_batch(inputs, *artifacts)
    return inputs, results, failures


def check_result(result: dict) -> None:
    probabilities = result["all_probabilities"]
    assert all(0.0 <= value <= 1.0 for value in probabilities.values())
    assert math.isclose(sum(probabilities.values()), 1.0, abs_tol=1e-6)
    assert result["classification"] == max(probabilities, key=probabilities.get)
    assert result["probability"] == probabilities[result["classification"]]
    assert math.isfinite(result["redshift"])


def test_every_input_is_classified_in_order(batch):
    inputs, results, failures = batch
    assert failures == []
    assert [result["input"] for result in results] == inputs
    for result in results:
        check_result(result)


def test_the_full_reference_light_curve_keeps_its_rows(batch, reference_table):
    _, results, _ = batch
    [result] = [
        r
        for r in results
        if r["object_id"] == REFERENCE_OBJECT and "_" not in Path(r["input"]).stem
    ]
    in_model_bands = np.isin(np.asarray(reference_table["band"], dtype=str), MODEL_BANDS)
    assert result["n_observations"] == int(in_model_bands.sum())


def test_the_first_epoch_and_a_single_row_are_classified(batch):
    _, results, _ = batch
    by_stem = {Path(result["input"]).stem: result for result in results}
    assert by_stem[f"{REFERENCE_OBJECT}_single_row"]["n_observations"] == 1
    assert by_stem[f"{REFERENCE_OBJECT}_first_epoch"]["n_observations"] >= 1


def test_results_carry_the_hashes_of_the_artifacts(batch, artifacts):
    _, results, _ = batch
    assert {result["model"] for result in results} == {artifacts[0]}
    assert len({result["model_sha256"] for result in results}) == 1
    assert len({result["classifier_sha256"] for result in results}) == 1


def test_an_input_redshift_model_flags_every_result(batch):
    # TEMPORARY: the interim model takes the redshift as input, so z = 1 is assumed.
    _, results, _ = batch
    for result in results:
        if result["redshift_error"] is None:
            assert result["redshift"] == 1.0
            assert result["warnings"] == [ASSUMED_REDSHIFT_WARNING]


def test_the_same_file_gives_the_same_result_in_a_new_batch(batch, artifacts, reference_files):
    _, results, _ = batch
    path = str(reference_files[0])
    [again], failures = classify_batch([path], *artifacts)
    assert failures == []
    [first] = [result for result in results if result["input"] == path]
    assert again["classification"] == first["classification"]
    for label, value in first["all_probabilities"].items():
        assert math.isclose(again["all_probabilities"][label], value, abs_tol=1e-6)


def test_the_command_line_prints_one_json_line_per_input(artifacts, reference_files, capfd):
    inputs = [str(path) for path in reference_files]
    code = cli.main([*inputs, "-m", artifacts[0], "-c", artifacts[1]])
    out, _ = capfd.readouterr()
    assert code == 0
    results = [json.loads(line) for line in out.splitlines()]
    assert [result["input"] for result in results] == inputs
