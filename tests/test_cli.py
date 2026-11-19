import json
import os
import sys

import pytest

from snpit_parsnip import __version__, cli
from snpit_parsnip.engine import EngineError
from snpit_parsnip.fetch import FetchError

RESULT_A = {"input": "a.parquet", "object_id": "A", "classification": "SN1a", "probability": 0.9}
RESULT_B = {"input": "b.parquet", "object_id": "B", "classification": "KN", "probability": 0.6}


def fake_batch(results=(), failures=(), error=None, noise=False):
    calls = []

    def classify_batch(inputs, model, classifier):
        calls.append((inputs, model, classifier))
        if noise:
            # parsnip prints from Python, LightGBM from C (file descriptor 1).
            print("parsnip progress")
            sys.stdout.flush()
            os.write(1, b"[LightGBM] native message\n")
        if error is not None:
            raise error
        return list(results), list(failures)

    classify_batch.calls = calls
    return classify_batch


def run_cli(monkeypatch, batch, *args):
    monkeypatch.setattr(cli, "classify_batch", batch)
    return cli.main([*args, "-m", "m.pt", "-c", "c.pkl"])


def test_json_lines_one_per_result_and_exit_zero(monkeypatch, capfd):
    batch = fake_batch(results=[RESULT_A, RESULT_B])
    code = run_cli(monkeypatch, batch, "a.parquet", "b.parquet")
    out, err = capfd.readouterr()
    assert code == 0
    assert [json.loads(line) for line in out.splitlines()] == [RESULT_A, RESULT_B]
    assert err == ""
    assert batch.calls == [(["a.parquet", "b.parquet"], "m.pt", "c.pkl")]


def test_a_single_input_prints_exactly_one_object(monkeypatch, capfd):
    run_cli(monkeypatch, fake_batch(results=[RESULT_A]), "a.parquet")
    out, _ = capfd.readouterr()
    assert out == json.dumps(RESULT_A) + "\n"


def test_library_output_goes_to_stderr_not_stdout(monkeypatch, capfd):
    run_cli(monkeypatch, fake_batch(results=[RESULT_A], noise=True), "a.parquet")
    out, err = capfd.readouterr()
    assert out == json.dumps(RESULT_A) + "\n"
    assert "parsnip progress" in err
    assert "[LightGBM] native message" in err


def test_failed_inputs_go_to_stderr_and_exit_one(monkeypatch, capfd):
    batch = fake_batch(results=[RESULT_A], failures=[("b.parquet", "No such file: b.parquet")])
    code = run_cli(monkeypatch, batch, "a.parquet", "b.parquet")
    out, err = capfd.readouterr()
    assert code == 1
    assert out == json.dumps(RESULT_A) + "\n"
    assert "snpit-parsnip-classify: failed: b.parquet: No such file: b.parquet" in err


def test_every_input_failing_prints_nothing_on_stdout(monkeypatch, capfd):
    code = run_cli(monkeypatch, fake_batch(failures=[("a.parquet", "bad")]), "a.parquet")
    out, _ = capfd.readouterr()
    assert code == 1
    assert out == ""


@pytest.mark.parametrize(
    "error",
    [FetchError("No such file: m.pt"), EngineError("Cannot load the model m.pt")],
)
def test_an_artifact_that_cannot_be_loaded_exits_one(monkeypatch, capfd, error):
    code = run_cli(monkeypatch, fake_batch(error=error), "a.parquet")
    out, err = capfd.readouterr()
    assert code == 1
    assert out == ""
    assert f"snpit-parsnip-classify: error: {error}" in err


def test_text_output_is_one_block_per_result(monkeypatch, capfd):
    batch = fake_batch(results=[RESULT_A, RESULT_B])
    run_cli(monkeypatch, batch, "a.parquet", "b.parquet", "--output-format", "text")
    out, _ = capfd.readouterr()
    blocks = out.rstrip("\n").split("\n\n")
    assert len(blocks) == 2
    assert blocks[0].splitlines()[0] == "input: a.parquet"
    assert "classification: KN" in blocks[1]


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["a.parquet"],
        ["a.parquet", "-m", "m.pt"],
        ["a.parquet", "-c", "c.pkl"],
        ["a.parquet", "-m", "m.pt", "-c", "c.pkl", "--output-format", "xml"],
    ],
)
def test_usage_errors_exit_two(capsys, args):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(args)
    assert exit_info.value.code == 2


def test_version(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out == f"snpit-parsnip-classify {__version__}\n"
