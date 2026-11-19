import pytest

from snpit_parsnip.uris import (
    HubFile,
    LocalPath,
    LocationError,
    S3Object,
    file_name,
    parse_location,
)


def test_a_plain_path_is_local():
    assert parse_location("data/lc.parquet") == LocalPath(path="data/lc.parquet")


def test_surrounding_whitespace_is_ignored():
    assert parse_location("  /tmp/lc.parquet\n") == LocalPath(path="/tmp/lc.parquet")


def test_s3_uri_is_split_into_bucket_and_key():
    assert parse_location("s3://my-bucket/a/b/lc.parquet") == S3Object(
        bucket="my-bucket", key="a/b/lc.parquet"
    )


@pytest.mark.parametrize("text", ["s3://", "s3://bucket", "s3://bucket/", "s3:///key"])
def test_s3_uri_without_bucket_or_key_is_rejected(text):
    with pytest.raises(LocationError, match="s3://<bucket>/<key>"):
        parse_location(text)


def test_hf_uri_with_revision():
    assert parse_location("hf://Roman-Supernova-PIT/snpit-parsnip/model.pt@abc123") == HubFile(
        repo_id="Roman-Supernova-PIT/snpit-parsnip", filename="model.pt", revision="abc123"
    )


def test_hf_uri_without_revision_uses_the_default_branch():
    assert parse_location("hf://owner/repo/sub/dir/model.pt") == HubFile(
        repo_id="owner/repo", filename="sub/dir/model.pt", revision=None
    )


@pytest.mark.parametrize(
    "text", ["hf://", "hf://owner", "hf://owner/repo", "hf://owner/repo/", "hf://owner/repo/m.pt@"]
)
def test_incomplete_hf_uri_is_rejected(text):
    with pytest.raises(LocationError, match="hf://<owner>/<repo>/<file>"):
        parse_location(text)


@pytest.mark.parametrize("text", ["https://example.com/m.pt", "gs://bucket/m.pt"])
def test_unknown_scheme_is_rejected(text):
    with pytest.raises(LocationError, match="Unsupported scheme"):
        parse_location(text)


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_location_is_rejected(text):
    with pytest.raises(LocationError, match="Empty location"):
        parse_location(text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("data/1004163.parquet", "1004163.parquet"),
        ("1004163.parquet", "1004163.parquet"),
        ("s3://bucket/a/b/lc.parquet", "lc.parquet"),
        ("hf://owner/repo/sub/model.pt@abc", "model.pt"),
    ],
)
def test_file_name_is_the_last_path_component(text, expected):
    assert file_name(parse_location(text)) == expected
