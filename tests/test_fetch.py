import hashlib

import boto3
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled
from moto import mock_aws

from snpit_parsnip.fetch import (
    FetchError,
    Fetchers,
    HuggingFaceFetcher,
    LocalFetcher,
    S3Fetcher,
    sha256_of,
)
from snpit_parsnip.uris import HubFile, LocalPath, S3Object

BUCKET = "test-bucket"


# Local


def test_local_fetcher_returns_an_existing_file(tmp_path):
    file = tmp_path / "lc.parquet"
    file.write_bytes(b"data")
    assert LocalFetcher().fetch(LocalPath(str(file))) == file


def test_local_fetcher_rejects_a_missing_file(tmp_path):
    with pytest.raises(FetchError, match="No such file"):
        LocalFetcher().fetch(LocalPath(str(tmp_path / "missing.parquet")))


def test_local_fetcher_rejects_a_folder(tmp_path):
    with pytest.raises(FetchError, match="No such file"):
        LocalFetcher().fetch(LocalPath(str(tmp_path)))


def test_a_fetcher_refuses_another_kind_of_location():
    with pytest.raises(TypeError, match="LocalFetcher cannot fetch"):
        LocalFetcher().fetch(S3Object("b", "k"))


# S3 (moto)


@pytest.fixture
def s3_client(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield client


def test_s3_fetcher_downloads_into_bucket_and_key_folders(s3_client, tmp_path):
    s3_client.put_object(Bucket=BUCKET, Key="a/b/lc.parquet", Body=b"light curve")
    path = S3Fetcher(tmp_path, client=s3_client).fetch(S3Object(BUCKET, "a/b/lc.parquet"))
    assert path == tmp_path / BUCKET / "a" / "b" / "lc.parquet"
    assert path.read_bytes() == b"light curve"


def test_s3_fetcher_reports_a_missing_object(s3_client, tmp_path):
    with pytest.raises(FetchError, match=f"Cannot download s3://{BUCKET}/missing.parquet"):
        S3Fetcher(tmp_path, client=s3_client).fetch(S3Object(BUCKET, "missing.parquet"))


def test_s3_fetcher_creates_its_client_on_first_use(s3_client, tmp_path):
    s3_client.put_object(Bucket=BUCKET, Key="lc.parquet", Body=b"x")
    fetcher = S3Fetcher(tmp_path)
    assert fetcher.client is None
    assert fetcher.fetch(S3Object(BUCKET, "lc.parquet")).read_bytes() == b"x"


# Hugging Face (fake download function, no network)


class FakeHubDownload:
    def __init__(self, path=None, error=None):
        self.path = path
        self.error = error
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return str(self.path)


def test_hub_fetcher_passes_repo_file_and_revision(tmp_path):
    cached = tmp_path / "model.pt"
    download = FakeHubDownload(path=cached)
    path = HuggingFaceFetcher(download).fetch(HubFile("owner/repo", "sub/model.pt", "abc123"))
    assert path == cached
    assert download.calls == [
        {"repo_id": "owner/repo", "filename": "sub/model.pt", "revision": "abc123"}
    ]


def test_hub_fetcher_without_revision_passes_none(tmp_path):
    download = FakeHubDownload(path=tmp_path / "m.pt")
    HuggingFaceFetcher(download).fetch(HubFile("owner/repo", "m.pt", None))
    assert download.calls[0]["revision"] is None


def test_hub_fetcher_offline_with_a_missing_file_reports_it():
    error = LocalEntryNotFoundError("file is not in the local cache and offline mode is on")
    fetcher = HuggingFaceFetcher(FakeHubDownload(error=error))
    with pytest.raises(FetchError, match=r"m\.pt from Hugging Face repository owner/repo \(abc\)"):
        fetcher.fetch(HubFile("owner/repo", "m.pt", "abc"))


def test_hub_fetcher_reports_a_network_error():
    # HTTP errors (missing repository, revision, file) are OSErrors too, like this one.
    error = OfflineModeIsEnabled("cannot reach the Hub")
    fetcher = HuggingFaceFetcher(FakeHubDownload(error=error))
    with pytest.raises(FetchError, match=r"owner/missing \(default branch\): cannot reach"):
        fetcher.fetch(HubFile("owner/missing", "m.pt", None))


# Dispatch and hashing


class RecordingFetcher:
    def __init__(self, name):
        self.name = name

    def fetch(self, location):
        return self.name


def test_fetchers_dispatch_by_kind_of_location():
    fetchers = Fetchers(
        local=RecordingFetcher("local"), s3=RecordingFetcher("s3"), hub=RecordingFetcher("hub")
    )
    assert fetchers.fetch(LocalPath("x")) == "local"
    assert fetchers.fetch(S3Object("b", "k")) == "s3"
    assert fetchers.fetch(HubFile("o/r", "f", None)) == "hub"


def test_sha256_of_matches_hashlib(tmp_path):
    file = tmp_path / "artifact.bin"
    content = b"parsnip" * 300_000  # more than one read chunk
    file.write_bytes(content)
    assert sha256_of(file) == hashlib.sha256(content).hexdigest()


def test_sha256_of_an_empty_file(tmp_path):
    file = tmp_path / "empty"
    file.write_bytes(b"")
    assert sha256_of(file) == hashlib.sha256(b"").hexdigest()
