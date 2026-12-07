"""The scorer's step after a blind run from b11 on: each named photo's kind, from the server's
log into the workflow's naming log.

From b11 on the workflow gets the false-alarm photos from the server's show_photo, and its
naming log (runs/rounds/<arm>/blind/naming_r<k>.json) has each photo's model and case with the
VLM's name, and no kind (improve/workflow.py). The server wrote each photo it showed, with the
photo's file and its kind by Open Images, to blind/shown.jsonl, which no tool reads out. This adds
"image" and "true_kind" to each row of the naming logs from there, as the logs of b1-b10 have
them, for scripts/blind_report.py. A row that has them already is left as it is.

Usage: uv run python scripts/blind_kinds.py b11 [b12 ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_synth.config import RUNS_DIR


def shown_photos(d: Path) -> dict[tuple[str, int], dict]:
    """(model, case) -> the photo's file and kind, from the server's show_photo rows."""
    out: dict[tuple[str, int], dict] = {}
    for line in (d / "shown.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["what"] != "photo":
            continue
        got = {"image": row["image"], "true_kind": row["kind"]}
        key = (row["model"], row["case"])
        if out.get(key, got) != got:
            raise RuntimeError(f"{d}: {key} was shown as two photos: {out[key]} and {got}")
        out[key] = got
    return out


def add_kinds(arm: str, root: Path = RUNS_DIR / "rounds") -> int:
    """Adds the kinds to every naming log of the arm; returns the rows it filled. RuntimeError
    for a named photo the server did not show: the log and shown.jsonl do not belong together."""
    d = root / arm / "blind"
    photos = shown_photos(d)
    filled = 0
    for f in sorted(d.glob("naming_r*.json")):
        rows = json.loads(f.read_text())
        for r in rows:
            if "true_kind" in r:
                continue
            key = (r["model"], r["case"])
            if key not in photos:
                raise RuntimeError(f"{f.name}: {key} is in no show_photo row of shown.jsonl")
            r |= photos[key]
            filled += 1
        f.write_text(json.dumps(rows, indent=1))
    return filled


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("arms", nargs="+")
    for arm in p.parse_args().arms:
        print(f"{arm}: {add_kinds(arm)} named photos given their kind")


if __name__ == "__main__":
    main()
