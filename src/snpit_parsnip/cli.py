"""Command line: ``snpit-parsnip-classify``."""

import argparse
import contextlib
import logging
import os
import sys
from collections.abc import Iterator

from snpit_parsnip import __version__
from snpit_parsnip.classify import classify_batch
from snpit_parsnip.engine import EngineError
from snpit_parsnip.fetch import FetchError
from snpit_parsnip.result import to_json_line, to_text
from snpit_parsnip.uris import LocationError

PROG = "snpit-parsnip-classify"
EXIT_OK = 0
EXIT_FAILED = 1


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the command line."""
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Classify transient light curves with ParSNIP. Results go to stdout, one per "
            "classified input; warnings and failures go to stderr."
        ),
        epilog=(
            "TEMPORARY: with a model that takes the redshift as input, every light curve is "
            "classified at z=1.0 (no redshift is available yet). A warning is printed and each "
            "result lists it under 'warnings'. Objects far from z=1 are classified unreliably."
        ),
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="light-curve Parquet files, local paths or s3:// URIs (one object per file)",
    )
    parser.add_argument(
        "-m",
        "--model",
        required=True,
        help="ParSNIP model (.pt): local path, s3:// or hf://owner/repo/file[@revision]",
    )
    parser.add_argument(
        "-c",
        "--classifier",
        required=True,
        help="ParSNIP classifier (pickle): local path, s3:// or hf://owner/repo/file[@revision]",
    )
    parser.add_argument(
        "--output-format",
        choices=("json", "text"),
        default="json",
        help="json: one JSON object per line (default); text: one block per input",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command line and return its exit code.

    Parameters
    ----------
    argv : list of str, optional
        Arguments without the program name; ``sys.argv[1:]`` if None.

    Returns
    -------
    int
        0 if every input was classified; 1 if an input failed or an artifact could not be
        loaded. A usage error exits with 2 (argparse).
    """
    args = build_parser().parse_args(argv)
    _log_warnings_to_stderr()
    try:
        with _stdout_to_stderr():
            results, failures = classify_batch(args.inputs, args.model, args.classifier)
    except (LocationError, FetchError, EngineError) as error:
        print(f"{PROG}: error: {error}", file=sys.stderr)
        return EXIT_FAILED

    for location, reason in failures:
        print(f"{PROG}: failed: {location}: {reason}", file=sys.stderr)
    if args.output_format == "json":
        lines = [to_json_line(result) for result in results]
        output = "\n".join(lines)
    else:
        blocks = [to_text(result) for result in results]
        output = "\n\n".join(blocks)
    if output:
        print(output)
    return EXIT_FAILED if failures else EXIT_OK


def _log_warnings_to_stderr() -> None:
    """Print the package's warnings (dropped rows and bands) to stderr."""
    logger = logging.getLogger("snpit_parsnip")
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(f"{PROG}: warning: %(message)s"))
    logger.handlers = [handler]
    logger.setLevel(logging.WARNING)
    logger.propagate = False


@contextlib.contextmanager
def _stdout_to_stderr() -> Iterator[None]:
    """Send everything written to stdout to stderr, so that stdout carries only results.

    parsnip prints from Python and LightGBM from C, so both ``sys.stdout`` and file
    descriptor 1 are redirected.
    """
    sys.stdout.flush()
    saved_stdout_fd = os.dup(1)
    try:
        os.dup2(2, 1)
        with contextlib.redirect_stdout(sys.stderr):
            yield
    finally:
        sys.stderr.flush()
        os.dup2(saved_stdout_fd, 1)
        os.close(saved_stdout_fd)
