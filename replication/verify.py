"""Inspect archived files and independently check policy and prediction results."""

import gzip
import hashlib
from pathlib import Path

from reproduce import AUDITS, HERE, run

ARCHIVE = HERE.parent / "results"


def verify_files(root):
    manifest = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    expected = {
        name: digest for digest, name in (row.split("  ", 1) for row in manifest)
    }
    actual = {path.name for path in root.iterdir() if path.name != "SHA256SUMS"}
    if actual != expected.keys():
        raise ValueError(
            f"Unexpected change to result file set: {actual ^ expected.keys()}"
        )
    for name, digest in expected.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Altered file: {name}")
    for tag, count in (("grid", 544_000), ("confirm", 32_000)):
        with gzip.open(root / f"{tag}_rows.csv.gz", "rt", encoding="utf-8") as stream:
            next(stream)
            if sum(1 for _ in stream) != count:
                raise ValueError(f"Unexpected record count in {tag}")
    print(
        f"Verified {len(expected)} result files and both compressed row counts.",
        flush=True,
    )


if __name__ == "__main__":
    verify_files(ARCHIVE)
    run(ARCHIVE, AUDITS)
    print("All archived result checks passed.")
