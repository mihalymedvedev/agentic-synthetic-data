import os
import time
from pathlib import Path

import pytest

from agentic_synth import db
from agentic_synth.bench import gen_speed
from agentic_synth.config import generators

TIME_L_STDERR = """
        5.12 real         1.03 user         0.88 sys
          2147483648  maximum resident set size
                   0  average shared memory size
         12884901888  peak memory footprint
"""


def test_parse_peak_prefers_footprint():
    assert gen_speed.parse_peak_gb(TIME_L_STDERR) == pytest.approx(12.884901888)


def test_parse_peak_falls_back_to_rss():
    assert gen_speed.parse_peak_gb("  1000000000  maximum resident set size\n") == 1.0


def test_parse_peak_missing():
    assert gen_speed.parse_peak_gb("no stats here") is None


def test_parse_swap():
    out = "vm.swapusage: total = 15360.00M  used = 13771.94M  free = 1588.06M  (encrypted)"
    assert gen_speed.parse_swap_gb(out) == pytest.approx(13.449, abs=1e-3)


def test_swap_is_unknown_where_sysctl_is_not_macos(monkeypatch):
    def no_sysctl(*a, **kw):
        raise FileNotFoundError("sysctl")

    def no_such_key(*a, **kw):  # Linux has a sysctl, without this key
        return gen_speed.subprocess.CompletedProcess(a, 255, "", "cannot stat vm/swapusage")

    monkeypatch.setattr(gen_speed.subprocess, "run", no_sysctl)
    assert gen_speed.swap_used_gb() is None
    monkeypatch.setattr(gen_speed.subprocess, "run", no_such_key)
    assert gen_speed.swap_used_gb() is None


def test_build_cmd_flags(tmp_path: Path):
    spec = generators()["z-image-turbo"]
    cmd = gen_speed.build_cmd(spec, "a hydrant", 512, [0, 1], tmp_path)
    assert cmd[0] == "mflux-generate-z-image-turbo"
    assert cmd[cmd.index("--seed") + 1 : cmd.index("--seed") + 3] == ["0", "1"]
    assert cmd[cmd.index("--width") + 1] == "512"
    assert cmd[cmd.index("--output") + 1].endswith("img.png")
    if not spec.saved_dir.is_dir():
        assert cmd[cmd.index("-q") + 1] == "8"


def test_bench_one_uses_gaps_between_images(tmp_path: Path):
    spec = generators()["z-image-turbo"]
    seen = []

    def fake_runner(cmd):
        out_dir = Path(cmd[cmd.index("--output") + 1]).parent
        seeds = cmd[cmd.index("--seed") + 1 : cmd.index("--output")]
        seen.append(len(seeds))
        t0 = time.time() + 20.0  # 20 s load, then images 4, 4 and 10 s apart
        for seed, offset in zip(seeds, [4, 8, 12, 22], strict=True):
            p = out_dir / f"img_seed_{seed}.png"
            p.write_bytes(b"png")
            os.utime(p, (t0 + offset, t0 + offset))
        return 0.0, 9.5

    row = gen_speed.bench_one(spec, 512, 3, "a hydrant", tmp_path, runner=fake_runner)
    assert seen == [4]
    assert row["per_image_s"] == pytest.approx(4.0)  # median of 4, 4, 10
    assert row["per_image_min_s"] == pytest.approx(4.0)
    assert row["load_s"] == pytest.approx(20.0, abs=0.5)
    assert row["peak_mem_gb"] == 9.5


def test_markdown_and_db_roundtrip():
    row = {
        "model": "z-image-turbo",
        "width": 512,
        "height": 512,
        "steps": 9,
        "quantize": 8,
        "n_images": 3,
        "load_s": 20.0,
        "per_image_s": 4.0,
        "per_image_min_s": 3.5,
        "peak_mem_gb": 7.5,
        "swap_used_gb": None,
        "machine": "test",
    }
    md = gen_speed.to_markdown([row], "test")
    assert "| z-image-turbo | 512x512 | 9 | q8 | 4.0 | 3.5 | 20 | 7.5 | n/a | 900 |" in md

    con = db.connect(":memory:")
    run_id = db.new_run(con, "gen_bench", {"n": 3})
    db.insert_gen_bench(con, run_id, row)
    got = con.execute("SELECT model, per_image_s, peak_mem_gb FROM gen_bench").fetchall()
    assert got == [("z-image-turbo", 4.0, 7.5)]


def test_det_tables_roundtrip():
    con = db.connect(":memory:")
    run_id = db.new_run(con, "det_baseline", {"n": 20})
    db.insert_det_run(
        con, run_id, "baseline_n20_s0", "baseline", 20, 0, 40, 180, "base.pt", "last.pt", 60.0
    )
    db.insert_det_ap(con, run_id, "baseline_n20_s0", "test", "fire hydrant", 0.5, 0.3)
    got = con.execute(
        "SELECT r.n_shot, a.class_name, a.ap50_95 FROM det_runs r JOIN det_ap a USING (run_id)"
    ).fetchall()
    assert got == [(20, "fire hydrant", 0.3)]
