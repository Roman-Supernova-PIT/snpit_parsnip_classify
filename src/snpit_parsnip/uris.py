"""Parse the locations of light curves and artifacts: local paths, ``s3://`` and ``hf://`` URIs."""

from dataclasses import dataclass

S3_PREFIX = "s3://"
HF_PREFIX = "hf://"
SCHEME_SEPARATOR = "://"


class LocationError(ValueError):
    """A location string that cannot be parsed."""


@dataclass(frozen=True)
class LocalPath:
    """A file on the local file system.

    Attributes
    ----------
    path : str
        The path as given.
    """

    path: str


@dataclass(frozen=True)
class S3Object:
    """An object in Amazon S3.

    Attributes
    ----------
    bucket : str
        Bucket name.
    key : str
        Object key.
    """

    bucket: str
    key: str


@dataclass(frozen=True)
class HubFile:
    """A file in a Hugging Face model repository.

    Attributes
    ----------
    repo_id : str
        Repository, ``<owner>/<name>``.
    filename : str
        Path of the file inside the repository.
    revision : str or None
        Commit hash, branch or tag; None for the repository's default branch.
    """

    repo_id: str
    filename: str
    revision: str | None


type Location = LocalPath | S3Object | HubFile


def parse_location(text: str) -> Location:
    """Parse a local path, ``s3://bucket/key`` or ``hf://owner/repo/file[@revision]``.

    Parameters
    ----------
    text : str
        The location as given by the user.

    Returns
    -------
    LocalPath or S3Object or HubFile
        The parsed location.

    Raises
    ------
    LocationError
        If the string is empty, has an unknown scheme, or misses a part of its scheme.
    """
    location = text.strip()
    if not location:
        raise LocationError("Empty location: expected a path, an s3:// URI or an hf:// URI")
    if location.startswith(S3_PREFIX):
        return _parse_s3(location)
    if location.startswith(HF_PREFIX):
        return _parse_hub(location)
    if SCHEME_SEPARATOR in location:
        scheme = location.partition(SCHEME_SEPARATOR)[0]
        raise LocationError(
            f"Unsupported scheme {scheme!r} in {location!r}: expected a local path, s3:// or hf://"
        )
    return LocalPath(path=location)


def file_name(location: Location) -> str:
    """Return the last path component of a location, such as ``lc.parquet``.

    Parameters
    ----------
    location : LocalPath or S3Object or HubFile
        A parsed location.

    Returns
    -------
    str
        The file name, without any directory or revision.
    """
    match location:
        case LocalPath():
            full_path = location.path
        case S3Object():
            full_path = location.key
        case HubFile():
            full_path = location.filename
    return full_path.replace("\\", "/").rpartition("/")[2]


def _parse_s3(location: str) -> S3Object:
    """Split ``s3://bucket/key`` into bucket and key."""
    bucket, _, key = location.removeprefix(S3_PREFIX).partition("/")
    if not bucket or not key:
        raise LocationError(f"Expected s3://<bucket>/<key>, got {location!r}")
    return S3Object(bucket=bucket, key=key)


def _parse_hub(location: str) -> HubFile:
    """Split ``hf://owner/repo/path/to/file@revision`` into its parts."""
    body = location.removeprefix(HF_PREFIX)
    # The revision follows the last "@"; a file name inside the repository holds no "@".
    path, has_revision, revision = body.rpartition("@")
    if not has_revision:
        path = body
    owner, _, rest = path.partition("/")
    repo_name, _, filename = rest.partition("/")
    has_every_part = bool(owner and repo_name and filename)
    if not has_every_part or (has_revision and not revision):
        raise LocationError(f"Expected hf://<owner>/<repo>/<file>[@<revision>], got {location!r}")
    return HubFile(
        repo_id=f"{owner}/{repo_name}",
        filename=filename,
        revision=revision if has_revision else None,
    )
