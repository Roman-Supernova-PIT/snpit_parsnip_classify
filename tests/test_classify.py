import logging

import pytest

from snpit_parsnip.classify import load_engine, run_batch
from snpit_parsnip.engine import EngineError, ModelSettings
from snpit_parsnip.fetch import FetchError, Fetchers, LocalFetcher, sha256_of
from snpit_parsnip.lightcurve import ASSUMED_REDSHIFT, ASSUMED_REDSHIFT_WARNING
from snpit_parsnip.result import ArtifactProvenance
from snpit_parsnip.uris import LocationError, S3Object
from tests.fakes import (
    DEFAULT_SETTINGS,
    FakeEngine,
    MappingFetcher,
    MissingFetcher,
    local_fetchers,
    write_light_curve,
)

PROVENANCE = ArtifactProvenance(
    model="m.pt", model_sha256="aa", classifier="c.pkl", classifier_sha256="bb"
)


INPUT_REDSHIFT_SETTINGS = ModelSettings(bands=DEFAULT_SETTINGS.bands, predicts_redshift=False)


def run(paths, engine=None, fetchers=None, settings=DEFAULT_SETTINGS):
    return run_batch(
        [str(path) for path in paths],
        engine or FakeEngine(settings),
        settings,
        PROVENANCE,
        fetchers or local_fetchers(),
    )


def test_every_light_curve_gets_a_result_in_input_order(tmp_path):
    first = write_light_curve(tmp_path / "first.parquet", name="SN-A")
    second = write_light_curve(tmp_path / "second.parquet", name="SN-B")
    results, failures = run([first, second])
    assert failures == []
    assert [result["object_id"] for result in results] == ["SN-A", "SN-B"]
    assert [result["input"] for result in results] == [str(first), str(second)]


def test_a_result_carries_counts_redshift_provenance_and_classification(tmp_path):
    path = write_light_curve(tmp_path / "lc.parquet")
    [result], _ = run([path])
    # F213 is not a model band, so 2 of the 3 rows in 2 bands reach the engine.
    assert result["n_observations"] == 2
    assert result["n_bands"] == 2
    assert result["redshift"] == 1.5
    assert result["redshift_error"] == 0.25
    assert result["model_sha256"] == "aa"
    assert result["classifier"] == "c.pkl"
    assert result["classification"] == "SN1a"
    assert result["probability"] == 0.7


def test_object_id_falls_back_to_the_file_stem(tmp_path):
    path = write_light_curve(tmp_path / "1004163.parquet")
    [result], _ = run([path])
    assert result["object_id"] == "1004163"


def test_one_bad_file_is_set_aside_and_the_others_classified(tmp_path):
    good_1 = write_light_curve(tmp_path / "a.parquet")
    missing = tmp_path / "missing.parquet"
    no_positive = write_light_curve(
        tmp_path / "b.parquet", rows=[(60000.0, "F106", -1.0, 1.0, 25.0)]
    )
    good_2 = write_light_curve(tmp_path / "c.parquet")
    results, failures = run([good_1, missing, no_positive, good_2])
    assert [result["input"] for result in results] == [str(good_1), str(good_2)]
    assert [location for location, _ in failures] == [str(missing), str(no_positive)]
    assert "No such file" in failures[0][1]
    assert "positive flux" in failures[1][1]


def test_a_file_that_is_not_parquet_is_set_aside(tmp_path):
    bad = tmp_path / "bad.parquet"
    bad.write_text("not parquet")
    results, failures = run([bad])
    assert results == []
    assert "Cannot read" in failures[0][1]


def test_an_unparsable_location_is_set_aside(tmp_path):
    results, failures = run(["https://example.com/lc.parquet"])
    assert results == []
    assert "Unsupported scheme" in failures[0][1]


def test_an_engine_failure_is_reported_for_its_own_file(tmp_path):
    good = write_light_curve(tmp_path / "good.parquet")
    rejected = write_light_curve(
        tmp_path / "rejected.parquet", rows=[(60000.0, "F106", 42.0, 1.0, 25.0)]
    )
    results, failures = run([rejected, good], engine=FakeEngine(fail_flux=42.0))
    assert [result["input"] for result in results] == [str(good)]
    assert failures == [(str(rejected), "ParSNIP cannot use this light curve: test")]


def test_two_files_naming_the_same_object_are_both_classified(tmp_path):
    first = write_light_curve(tmp_path / "a.parquet", name="same")
    second = write_light_curve(tmp_path / "b.parquet", name="same")
    engine = FakeEngine()
    results, failures = run([first, second], engine=engine)
    assert failures == []
    assert [result["object_id"] for result in results] == ["same", "same"]
    engine_ids = [light_curve.meta["object_id"] for light_curve in engine.batches[0]]
    assert len(set(engine_ids)) == 2


def test_all_light_curves_go_to_the_engine_in_one_batch(tmp_path):
    paths = [write_light_curve(tmp_path / f"{index}.parquet") for index in range(3)]
    engine = FakeEngine()
    run(paths, engine=engine)
    assert len(engine.batches) == 1
    assert len(engine.batches[0]) == 3


def test_a_batch_failure_of_the_engine_is_raised(tmp_path):
    path = write_light_curve(tmp_path / "lc.parquet")
    with pytest.raises(EngineError, match="broken"):
        run([path], engine=FakeEngine(error=EngineError("broken")))


def test_dropped_rows_are_logged_with_the_input(tmp_path, caplog):
    path = write_light_curve(tmp_path / "lc.parquet")
    with caplog.at_level(logging.WARNING, logger="snpit_parsnip"):
        run([path])
    assert f"{path}: dropped row(s) in bands the model does not have: F213 (1)" in caplog.messages


def test_s3_light_curves_are_fetched_by_the_s3_fetcher(tmp_path):
    local_copy = write_light_curve(tmp_path / "copy.parquet", name="from-s3")
    location = S3Object("bucket", "lcs/obj.parquet")
    fetchers = Fetchers(
        local=MissingFetcher(), s3=MappingFetcher({location: local_copy}), hub=MissingFetcher()
    )
    [result], failures = run(["s3://bucket/lcs/obj.parquet"], fetchers=fetchers)
    assert failures == []
    assert result["input"] == "s3://bucket/lcs/obj.parquet"


# load_engine


def test_load_engine_hashes_the_fetched_files_and_loads_once(tmp_path):
    model = tmp_path / "m.pt"
    classifier = tmp_path / "c.pkl"
    model.write_bytes(b"model bytes")
    classifier.write_bytes(b"classifier bytes")
    built = []

    def make_engine(model_path, classifier_path):
        engine = FakeEngine()
        built.append((model_path, classifier_path, engine))
        return engine

    fetchers = Fetchers(local=LocalFetcher(), s3=MissingFetcher(), hub=MissingFetcher())
    engine, settings, provenance = load_engine(str(model), str(classifier), fetchers, make_engine)
    assert built == [(model, classifier, engine)]
    assert engine.loaded
    assert settings == DEFAULT_SETTINGS
    assert provenance == ArtifactProvenance(
        model=str(model),
        model_sha256=sha256_of(model),
        classifier=str(classifier),
        classifier_sha256=sha256_of(classifier),
    )


def test_load_engine_reports_a_missing_artifact(tmp_path):
    with pytest.raises(FetchError, match="No such file"):
        load_engine(str(tmp_path / "m.pt"), "c.pkl", local_fetchers(), lambda m, c: FakeEngine())


def test_load_engine_reports_a_bad_location():
    with pytest.raises(LocationError):
        load_engine("ftp://host/m.pt", "c.pkl", local_fetchers(), lambda m, c: FakeEngine())


# The assumed redshift (TEMPORARY)


def test_an_input_redshift_model_warns_once_and_flags_every_result(tmp_path, caplog):
    paths = [write_light_curve(tmp_path / f"{index}.parquet") for index in range(2)]
    engine = FakeEngine(INPUT_REDSHIFT_SETTINGS)
    with caplog.at_level(logging.WARNING, logger="snpit_parsnip"):
        results, failures = run(paths, engine=engine, settings=INPUT_REDSHIFT_SETTINGS)
    assert failures == []
    assert caplog.messages.count(ASSUMED_REDSHIFT_WARNING) == 1
    assert all(result["warnings"] == [ASSUMED_REDSHIFT_WARNING] for result in results)
    assert all(lc.meta["redshift"] == ASSUMED_REDSHIFT for lc in engine.batches[0])


def test_a_redshift_predicting_model_has_no_warning(tmp_path, caplog):
    path = write_light_curve(tmp_path / "lc.parquet")
    with caplog.at_level(logging.WARNING, logger="snpit_parsnip"):
        [result], _ = run([path])
    assert result["warnings"] == []
    assert ASSUMED_REDSHIFT_WARNING not in caplog.messages
