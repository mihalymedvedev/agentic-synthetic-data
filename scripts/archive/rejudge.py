"""Judge a pseudo-labelled folder again with the current judge, keeping its labels.

Day 4: judge v2 on the pool the person labelled, so the comparison uses the boxes they saw (the
judge may still remove further boxes that fail its crop check).
Usage: uv run python scripts/archive/rejudge.py runs/gen/judge_pool
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from agentic_synth import db
from agentic_synth.models.vlm import Vlm
from agentic_synth.tools import judge as jd


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("folder", type=Path)
    folder = p.parse_args().folder
    con = db.connect()
    run = db.new_run(con, "judge", {"folder": str(folder), "threshold": jd.THRESHOLD, "v": 2})
    vlm = Vlm()
    js = jd.judge_images(folder, vlm, con, run)
    vlm.close()
    con.close()
    print(
        f"{run}: {len(js)} judged, {sum(j['passed'] for j in js)} passed, "
        f"{sum(j['n_dropped'] for j in js)} further boxes removed; weakest on failures: "
        f"{dict(Counter(j['weakest'] for j in js if not j['passed']))}"
    )


if __name__ == "__main__":
    main()
