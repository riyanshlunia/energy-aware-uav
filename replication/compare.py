"""Compare the scientific columns from a fresh replay with the saved reference."""

import argparse
from pathlib import Path

import pandas as pd

from verify import ARCHIVE, verify_files

TIMING = {"setup_us", "decision_us", "median_us", "p95_us", "us"}


def compare(directory):
    verify_files(ARCHIVE)
    if directory.resolve() == ARCHIVE.resolve():
        raise ValueError("Choose a new run, not the archive.")
    tables = sorted(ARCHIVE.glob("*.csv*"))
    for original in tables:

        def read(path):
            # Preserve exact round-tripping of source float literals.
            frame = pd.read_csv(path, float_precision="round_trip")
            return frame.drop(columns=TIMING.intersection(frame.columns))

        reference = read(original)
        replay = read(directory / original.name)
        # Exact identifiers and counts. Tolerate tiny platform-specific rounding
        # differences for continuous values, including regenerated intervals.
        discrete = reference.select_dtypes(exclude="floating").columns
        pd.testing.assert_frame_equal(
            reference[discrete], replay[discrete], check_exact=True, obj=original.name
        )
        pd.testing.assert_frame_equal(
            reference,
            replay,
            check_exact=False,
            atol=1e-9,
            rtol=1e-8,
            obj=original.name,
        )
    print(f"All {len(tables)} replayed scientific tables agree. Host timings excluded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    compare(parser.parse_args().directory)
