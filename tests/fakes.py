"""In-memory fakes for the engine and the fetchers."""

from pathlib import Path

from astropy.table import Table

from snpit_parsnip.engine import ClassifierEngine, ModelSettings, Prediction, RedshiftRequirement
from snpit_parsnip.fetch import ArtifactFetcher, FetchError, Fetchers, LocalFetcher
from snpit_parsnip.result import REDSHIFT_PREDICTED
from snpit_parsnip.uris import Location

DEFAULT_SETTINGS = ModelSettings(
    bands=("f062", "f087", "f106", "f129", "f158", "f184"),
    redshift_requirement=RedshiftRequirement.NONE,
)
PROBABILITIES = {"SN1a": 0.7, "CCSN": 0.2, "KN": 0.1}


class FakeEngine(ClassifierEngine):
    """Returns fixed predictions; fails the light curves whose first flux is ``fail_flux``."""

    def __init__(self, settings=DEFAULT_SETTINGS, fail_flux=None, error=None):
        self.settings = settings
        self.fail_flux = fail_flux
        self.error = error
        self.loaded = False
        self.batches = []

    def load(self) -> ModelSettings:
        self.loaded = True
        return self.settings

    def classify(self, light_curves):
        if self.error is not None:
            raise self.error
        self.batches.append(light_curves)
        predictions = {}
        failures = {}
        for light_curve in light_curves:
            object_id = light_curve.meta["object_id"]
            if self.fail_flux is not None and light_curve["flux"][0] == self.fail_flux:
                failures[object_id] = "ParSNIP cannot use this light curve: test"
            else:
                predictions[object_id] = Prediction(
                    redshift=1.5,
                    redshift_error=0.25,
                    redshift_source=REDSHIFT_PREDICTED,
                    probabilities=dict(PROBABILITIES),
                )
        return predictions, failures


class MissingFetcher(ArtifactFetcher):
    """Fails every fetch."""

    def fetch(self, location: Location) -> Path:
        raise FetchError(f"cannot fetch {location!r}")


class MappingFetcher(ArtifactFetcher):
    """Returns a prepared local file for each location."""

    def __init__(self, files):
        self.files = files

    def fetch(self, location: Location) -> Path:
        return self.files[location]


def local_fetchers() -> Fetchers:
    """Real local fetcher; S3 and Hugging Face fail."""
    return Fetchers(local=LocalFetcher(), s3=MissingFetcher(), hub=MissingFetcher())


def write_light_curve(path: Path, rows=None, **meta) -> Path:
    """Write a Parquet light curve with metadata, like the pipeline's files."""
    rows = rows or [
        (60000.0, "F106", 100.0, 10.0, 25.0),
        (60001.0, "F158", 200.0, 10.0, 25.0),
        (60002.0, "F213", 300.0, 10.0, 25.0),
    ]
    table = Table(rows=rows, names=("mjd", "band", "flux", "flux_err", "zpt"))
    table.meta.update(meta)
    table.write(path, format="parquet")
    return path
