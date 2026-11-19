"""Fetch light curves and artifacts to local files: local paths, Amazon S3 and Hugging Face Hub."""

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

from snpit_parsnip.uris import HubFile, LocalPath, Location, S3Object

HASH_CHUNK_BYTES = 1024 * 1024

# hf_hub_download's signature, for a fake in tests: (repo_id, filename, revision=...) -> path.
type HubDownload = Callable[..., Any]


class FetchError(OSError):
    """A file that cannot be found or downloaded."""


class ArtifactFetcher(ABC):
    """Make a file available on the local file system."""

    @abstractmethod
    def fetch(self, location: Location) -> Path:
        """Return a local path holding the file at ``location``.

        Parameters
        ----------
        location : LocalPath or S3Object or HubFile
            The file to fetch; each fetcher handles one kind.

        Returns
        -------
        pathlib.Path
            A readable local file.

        Raises
        ------
        FetchError
            If the file cannot be found or downloaded.
        """


class LocalFetcher(ArtifactFetcher):
    """Check that a local file exists and return its path."""

    def fetch(self, location: Location) -> Path:
        """Return the path of an existing local file."""
        if not isinstance(location, LocalPath):
            raise TypeError(f"LocalFetcher cannot fetch {location!r}")
        path = Path(location.path).expanduser()
        if not path.is_file():
            raise FetchError(f"No such file: {location.path}")
        return path


class S3Fetcher(ArtifactFetcher):
    """Download an S3 object into a local folder.

    Parameters
    ----------
    download_dir : pathlib.Path
        Folder for the downloads; each object goes to ``<download_dir>/<bucket>/<key>``.
    client : botocore client, optional
        An S3 client; one is created with boto3's default credentials on first use.
    """

    def __init__(self, download_dir: Path, client: Any = None) -> None:
        self.download_dir = download_dir
        self.client = client

    def fetch(self, location: Location) -> Path:
        """Download the object and return the local path."""
        if not isinstance(location, S3Object):
            raise TypeError(f"S3Fetcher cannot fetch {location!r}")
        # Imported here so that runs without S3 never pay for importing boto3.
        from botocore.exceptions import BotoCoreError, ClientError

        target = self.download_dir / location.bucket / location.key
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._client().download_file(location.bucket, location.key, str(target))
        except (BotoCoreError, ClientError) as error:
            raise FetchError(
                f"Cannot download s3://{location.bucket}/{location.key}: {error}"
            ) from error
        return target

    def _client(self) -> Any:
        """Return the S3 client, creating it on first use."""
        if self.client is None:
            import boto3

            self.client = boto3.client("s3")
        return self.client


class HuggingFaceFetcher(ArtifactFetcher):
    """Download a file from a Hugging Face model repository into the Hugging Face cache.

    Hugging Face's own environment variables apply (``HF_HUB_CACHE``, ``HF_HUB_OFFLINE``): with
    ``HF_HUB_OFFLINE=1`` the file is taken from the cache with no network access.

    Parameters
    ----------
    download : callable, optional
        The download function, ``huggingface_hub.hf_hub_download`` unless replaced in tests.
    """

    def __init__(self, download: HubDownload = hf_hub_download) -> None:
        self.download = download

    def fetch(self, location: Location) -> Path:
        """Download (or find in the cache) the file and return its local path."""
        if not isinstance(location, HubFile):
            raise TypeError(f"HuggingFaceFetcher cannot fetch {location!r}")
        revision_text = location.revision or "default branch"
        try:
            local_path = self.download(
                repo_id=location.repo_id, filename=location.filename, revision=location.revision
            )
        except (OSError, EntryNotFoundError) as error:
            raise FetchError(
                f"Cannot fetch {location.filename} from Hugging Face repository "
                f"{location.repo_id} ({revision_text}): {error}"
            ) from error
        return Path(str(local_path))


@dataclass(frozen=True)
class Fetchers:
    """One fetcher per kind of location.

    Attributes
    ----------
    local, s3, hub : ArtifactFetcher
        Fetchers for local paths, S3 objects and Hugging Face files.
    """

    local: ArtifactFetcher
    s3: ArtifactFetcher
    hub: ArtifactFetcher

    def fetch(self, location: Location) -> Path:
        """Fetch a location with the fetcher of its kind."""
        match location:
            case LocalPath():
                fetcher = self.local
            case S3Object():
                fetcher = self.s3
            case HubFile():
                fetcher = self.hub
        return fetcher.fetch(location)


def default_fetchers(download_dir: Path) -> Fetchers:
    """Return the real fetchers, with S3 downloads going into ``download_dir``.

    Parameters
    ----------
    download_dir : pathlib.Path
        Folder for S3 downloads, usually a temporary folder.

    Returns
    -------
    Fetchers
    """
    return Fetchers(local=LocalFetcher(), s3=S3Fetcher(download_dir), hub=HuggingFaceFetcher())


def sha256_of(path: Path) -> str:
    """Return the SHA-256 of a file as a hex string.

    Parameters
    ----------
    path : pathlib.Path
        A local file.

    Returns
    -------
    str
        64 lowercase hex digits.
    """
    digest = hashlib.sha256()
    with path.open("rb") as file:
        chunk = file.read(HASH_CHUNK_BYTES)
        while chunk:
            digest.update(chunk)
            chunk = file.read(HASH_CHUNK_BYTES)
    return digest.hexdigest()
