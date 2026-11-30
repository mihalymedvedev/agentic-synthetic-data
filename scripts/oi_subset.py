"""The part of Open Images' train box annotations that the bear/panda sets are built from.

Open Images V7's train boxes are one CSV file of about 2 GB, oidv6-train-annotations-bbox.csv
(docs/reproduce.md has where to get it). data/bears.py reads only the boxes of eleven classes
from it: bear, brown bear, polar bear, panda and the seven look-alike kinds (bears.MIDS). This
keeps the header and those rows, in the file's order, as train-annotations-bbox-subset.csv, the
file the builders expect in data/oi/csv. The validation and test files are small enough to be
used whole.

The subset the experiments used has 60,528 rows (ROWS) and the checksum SHA256, and the script
says whether its output is that file.

Usage: uv run python scripts/oi_subset.py <oidv6-train-annotations-bbox.csv> [--out FILE]
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Iterable, Iterator
from pathlib import Path

from agentic_synth.data.bears import CSV_DIR, CSV_FOR, MIDS

ROWS = 60528
SHA256 = "df602530557de4b95b761cae06f88ed4fa5cb45574d1a855f0876f2a98f3ead5"


def subset(lines: Iterable[bytes]) -> Iterator[bytes]:
    """The header, then every row whose LabelName is one of bears.MIDS, each as it came. A
    line with no LabelName cell, a blank one or one cut short, is no row and is left out."""
    it = iter(lines)
    header = next(it)
    col = header.rstrip(b"\r\n").split(b",").index(b"LabelName")
    mids = {m.encode() for m in MIDS}
    yield header
    for line in it:
        cells = line.split(b",", col + 1)
        if len(cells) > col and cells[col] in mids:
            yield line


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("source", type=Path, help="Open Images' whole train box file")
    p.add_argument("--out", type=Path, default=CSV_DIR / CSV_FOR["train"])
    p.add_argument("--force", action="store_true", help="write over an existing --out")
    args = p.parse_args(argv)
    if args.out.exists() and not args.force:
        raise SystemExit(f"[oi] {args.out} exists; --force writes over it")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    digest, rows = hashlib.sha256(), -1  # the header is not a row
    tmp = args.out.with_name(args.out.name + ".part")
    with args.source.open("rb") as src, tmp.open("wb") as dst:
        for line in subset(src):
            dst.write(line)
            digest.update(line)
            rows += 1
    tmp.replace(args.out)
    print(f"[oi] {args.out}: {rows} rows, sha256 {digest.hexdigest()}")
    if digest.hexdigest() == SHA256:
        print("[oi] the same file as the experiments'")
    else:
        print(
            f"[oi] WARNING: not the experiments' file ({ROWS} rows, sha256 {SHA256}): the "
            "source is another version of the annotations, and the sets built from it may "
            "differ"
        )


if __name__ == "__main__":
    main()
