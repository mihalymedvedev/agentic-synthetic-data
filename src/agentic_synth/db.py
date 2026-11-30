"""DuckDB store: every run, image, score and metric ends up here, so reports are plain SQL."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from agentic_synth.config import DB_PATH
from agentic_synth.data.splits import TARGETS

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id      VARCHAR PRIMARY KEY,
    kind        VARCHAR NOT NULL,
    started_at  TIMESTAMP NOT NULL,
    config      JSON
);
CREATE TABLE IF NOT EXISTS gen_bench (
    run_id        VARCHAR NOT NULL,
    model         VARCHAR NOT NULL,
    width         INTEGER NOT NULL,
    height        INTEGER NOT NULL,
    steps         INTEGER NOT NULL,
    quantize      INTEGER,
    n_images      INTEGER NOT NULL,
    load_s        DOUBLE,
    per_image_s   DOUBLE NOT NULL,
    peak_mem_gb   DOUBLE,
    machine       VARCHAR
);
ALTER TABLE gen_bench ADD COLUMN IF NOT EXISTS per_image_min_s DOUBLE;
ALTER TABLE gen_bench ADD COLUMN IF NOT EXISTS swap_used_gb DOUBLE;
CREATE TABLE IF NOT EXISTS det_runs (
    run_id        VARCHAR NOT NULL,
    name          VARCHAR NOT NULL,
    role          VARCHAR NOT NULL,   -- base | baseline | agent
    n_shot        INTEGER,
    seed          INTEGER,
    epochs        INTEGER NOT NULL,
    train_images  INTEGER NOT NULL,
    start_weights VARCHAR,
    weights       VARCHAR NOT NULL,
    train_s       DOUBLE
);
CREATE TABLE IF NOT EXISTS det_ap (
    run_id      VARCHAR NOT NULL,
    name        VARCHAR NOT NULL,
    split       VARCHAR NOT NULL,     -- base_val | dev | test
    class_name  VARCHAR NOT NULL,
    ap50        DOUBLE,
    ap50_95     DOUBLE
);
CREATE TABLE IF NOT EXISTS gen_images (
    run_id      VARCHAR NOT NULL,
    image_id    VARCHAR NOT NULL,
    mode        VARCHAR NOT NULL,     -- free | layout | insert
    class_name  VARCHAR NOT NULL,
    generator   VARCHAR NOT NULL,
    seed        BIGINT NOT NULL,
    width       INTEGER NOT NULL,
    height      INTEGER NOT NULL,
    prompt      VARCHAR NOT NULL,
    req_box     JSON,                 -- requested xyxy in pixels (layout, insert)
    background  VARCHAR,              -- reference photo (insert)
    path        VARCHAR NOT NULL,
    gen_s       DOUBLE
);
CREATE TABLE IF NOT EXISTS synth_labels (
    run_id      VARCHAR NOT NULL,
    folder      VARCHAR NOT NULL,
    image_id    VARCHAR NOT NULL,
    class_name  VARCHAR NOT NULL,
    mode        VARCHAR NOT NULL,
    kept        BOOLEAN NOT NULL,
    reason      VARCHAR NOT NULL,
    iou_req     DOUBLE,               -- requested box vs best OWLv2 box of the class
    n_target    INTEGER NOT NULL,
    n_base      INTEGER NOT NULL,
    boxes       JSON
);
CREATE TABLE IF NOT EXISTS judge_scores (
    run_id      VARCHAR NOT NULL,
    folder      VARCHAR NOT NULL,
    image_id    VARCHAR NOT NULL,
    class_name  VARCHAR NOT NULL,
    p_present   DOUBLE,
    p_real      DOUBLE,
    p_crop      DOUBLE,
    p_extra     DOUBLE,
    iou_ground  DOUBLE,               -- the VLM's own box vs the label box
    score       DOUBLE NOT NULL,
    passed      BOOLEAN NOT NULL
);
ALTER TABLE judge_scores ADD COLUMN IF NOT EXISTS ground_ok BOOLEAN;
ALTER TABLE judge_scores ADD COLUMN IF NOT EXISTS p_place DOUBLE;     -- judge v2 (day 4)
ALTER TABLE judge_scores ADD COLUMN IF NOT EXISTS p_complete DOUBLE;
ALTER TABLE judge_scores ADD COLUMN IF NOT EXISTS n_dropped INTEGER;  -- further boxes removed
CREATE TABLE IF NOT EXISTS failure_slices (
    run_id      VARCHAR NOT NULL,
    model       VARCHAR NOT NULL,
    class_name  VARCHAR NOT NULL,
    tag         VARCHAR NOT NULL,     -- all, small, night, occluded, ...
    n           INTEGER NOT NULL,     -- target objects in D_dev with the tag
    recall      DOUBLE NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_steps (
    run_id         VARCHAR NOT NULL,
    step           INTEGER NOT NULL,  -- planner turn
    kind           VARCHAR NOT NULL,  -- plan | tool
    name           VARCHAR NOT NULL,  -- planner name or tool name
    args           JSON,              -- tool arguments (plan: the calls it asked for)
    text           VARCHAR,           -- planner text, or the tool result
    is_error       BOOLEAN,
    seconds        DOUBLE,
    minutes        DOUBLE,            -- since the run started
    input_tokens   INTEGER,
    output_tokens  INTEGER,
    usd            DOUBLE
);
CREATE TABLE IF NOT EXISTS agent_runs (
    run_id      VARCHAR NOT NULL,
    planner     VARCHAR NOT NULL,
    model       VARCHAR,
    stop        VARCHAR NOT NULL,     -- done | budget | refusal | max_tokens
    steps       INTEGER,
    minutes     DOUBLE,
    images      INTEGER,
    trainings   INTEGER,
    usd         DOUBLE,
    report      VARCHAR
);
CREATE TABLE IF NOT EXISTS human_labels (
    folder      VARCHAR NOT NULL,
    image_id    VARCHAR NOT NULL,
    class_name  VARCHAR NOT NULL,
    mode        VARCHAR NOT NULL,
    verdict     VARCHAR NOT NULL,     -- good | bad
    reason      VARCHAR,
    labeled_at  VARCHAR
);
"""


def connect(path: Path | str = DB_PATH) -> duckdb.DuckDBPyConnection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(SCHEMA)
    return con


def new_run(con: duckdb.DuckDBPyConnection, kind: str, config: dict | None = None) -> str:
    run_id = f"{kind}-{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    con.execute(
        "INSERT INTO runs VALUES (?, ?, ?, ?)",
        [run_id, kind, datetime.now(UTC).replace(tzinfo=None), json.dumps(config or {})],
    )
    return run_id


def insert_gen_bench(con: duckdb.DuckDBPyConnection, run_id: str, row: dict) -> None:
    cols = [
        "model", "width", "height", "steps", "quantize", "n_images",
        "load_s", "per_image_s", "per_image_min_s", "peak_mem_gb", "swap_used_gb", "machine",
    ]  # fmt: skip
    con.execute(
        f"INSERT INTO gen_bench (run_id, {', '.join(cols)}) VALUES (?{', ?' * len(cols)})",
        [run_id, *(row.get(c) for c in cols)],
    )


def insert_det_run(
    con: duckdb.DuckDBPyConnection,
    run_id: str,
    name: str,
    role: str,
    n_shot: int | None,
    seed: int | None,
    epochs: int,
    train_images: int,
    start_weights: str,
    weights: str,
    train_s: float,
) -> None:
    con.execute(
        "INSERT INTO det_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [run_id, name, role, n_shot, seed, epochs, train_images, start_weights, weights, train_s],
    )


def insert_det_ap(
    con: duckdb.DuckDBPyConnection,
    run_id: str,
    name: str,
    split: str,
    class_name: str,
    ap50: float,
    ap50_95: float,
) -> None:
    con.execute(
        "INSERT INTO det_ap VALUES (?, ?, ?, ?, ?, ?)",
        [run_id, name, split, class_name, ap50, ap50_95],
    )


def insert_gen_image(con: duckdb.DuckDBPyConnection, run_id: str, row: dict) -> None:
    cols = ["image_id", "mode", "class_name", "generator", "seed", "width", "height", "prompt"]
    con.execute(
        "INSERT INTO gen_images VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            run_id,
            *(row[c] for c in cols),
            json.dumps(row.get("box")),
            row.get("background"),
            row["path"],
            row.get("gen_s"),
        ],
    )


def insert_synth_label(con: duckdb.DuckDBPyConnection, run_id: str, folder: str, d: dict) -> None:
    n_target = sum(b["source"] == "owlv2" and b["class_name"] in TARGETS for b in d["boxes"])
    con.execute(
        "INSERT INTO synth_labels VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            run_id,
            folder,
            d["image_id"],
            d["class_name"],
            d["mode"],
            d["kept"],
            d["reason"],
            d["iou_req"],
            n_target,
            len(d["boxes"]) - n_target,
            json.dumps(d["boxes"]),
        ],
    )


def insert_judge_score(con: duckdb.DuckDBPyConnection, run_id: str, folder: str, j: dict) -> None:
    cols = ["image_id", "class_name", "p_present", "p_real", "p_crop", "p_place", "p_extra",
            "p_complete", "iou_ground", "ground_ok", "n_dropped", "score", "passed"]  # fmt: skip
    con.execute(
        f"INSERT INTO judge_scores (run_id, folder, {', '.join(cols)}) "
        f"VALUES (?, ?{', ?' * len(cols)})",
        [run_id, folder, *(j.get(c) for c in cols)],
    )


def replace_human_labels(con: duckdb.DuckDBPyConnection, folder: str, labels: dict) -> None:
    """All labels of one folder, from scripts/judge_review.py's human.json."""
    con.execute("DELETE FROM human_labels WHERE folder = ?", [folder])
    for image_id, h in labels.items():
        con.execute(
            "INSERT INTO human_labels VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                folder,
                image_id,
                h["class_name"],
                h["mode"],
                h["verdict"],
                h.get("reason"),
                h.get("at"),
            ],
        )


def insert_failure_slices(con: duckdb.DuckDBPyConnection, run_id: str, report: dict) -> None:
    rows = [{"tag": "all", "n": report["n_objects"], "recall": report["recall"]}]
    for r in rows + report["slices"]:
        con.execute(
            "INSERT INTO failure_slices VALUES (?, ?, ?, ?, ?, ?)",
            [run_id, report["model_id"], report["class_name"], r["tag"], r["n"], r["recall"]],
        )


def insert_agent_step(con: duckdb.DuckDBPyConnection, run_id: str, row: dict) -> None:
    con.execute(
        "INSERT INTO agent_steps VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            run_id,
            row["step"],
            row["kind"],
            row["name"],
            json.dumps(row.get("args")),
            row.get("text", row.get("result")),
            row.get("is_error"),
            row.get("seconds"),
            row.get("minutes"),
            row.get("input_tokens"),
            row.get("output_tokens"),
            row.get("usd"),
        ],
    )


def insert_agent_run(con: duckdb.DuckDBPyConnection, s: dict) -> None:
    cols = ["run_id", "planner", "model", "stop", "steps", "minutes", "images", "trainings",
            "usd", "report"]  # fmt: skip
    con.execute(
        f"INSERT INTO agent_runs ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
        [s[c] for c in cols],
    )
