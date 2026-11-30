import math

import pytest

from agentic_synth.detector.yolo import per_class_ap, summarise


def test_per_class_ap_and_summary():
    names = {0: "person", 10: "fire hydrant", 11: "stop sign"}
    all_ap = [[0.6] * 10, [0.5, 0.4, 0.4, 0.3, 0.3, 0.2, 0.2, 0.1, 0.1, 0.0], [0.9] * 10]
    ap = per_class_ap(all_ap, [0, 10, 11], names)
    assert ap["fire hydrant"][0] == 0.5
    assert math.isclose(ap["fire hydrant"][1], 0.25)
    s = summarise(ap)
    assert s["parking meter"] == 0.0  # absent class counts as 0
    assert math.isclose(s["base_classes_mAP"], 0.6)


def test_epochs_for_equal_steps():
    from agentic_synth.detector.yolo import epochs_for

    assert epochs_for(180, 1000) == 167  # 6 steps per epoch
    assert epochs_for(900, 1000) == 34  # 29 steps per epoch
    assert epochs_for(10000, 1000) == 10  # floor


def test_report_table_mean_and_spread():
    from agentic_synth.detector.report import table
    from agentic_synth.detector.yolo import BASELINE_ROLE

    rows = []
    for seed, ap in [(0, 0.2), (1, 0.4)]:
        for t in ("fire hydrant", "stop sign", "parking meter"):
            rows.append((BASELINE_ROLE, 20, seed, 167, 60.0, "test", t, ap))
            rows.append(("baseline", 20, seed, 167, 60.0, "test", t, 0.1))
        rows.append((BASELINE_ROLE, 20, seed, 167, 60.0, "test", "person", 0.5))
    out = table(rows, "test")
    assert out[2].startswith("| baseline N = 20 | 2 | 30.0 ± 14.1 |")
    assert out[2].endswith("| 30.0 ± 14.1 | 50.0 ± 0.0 |")
    assert out[3].startswith("| old recipe (AdamW 1.2e-4), N = 20 | 2 | 10.0 ± 0.0 |")


def test_the_baseline_report_is_not_written_from_an_empty_database(tmp_path, capsys):
    """On a clone there is no runs/asd.duckdb. Once the command made an empty one and wrote the
    published reports/baseline.md over with two empty tables."""
    from agentic_synth import db
    from agentic_synth.detector import report
    from agentic_synth.detector.yolo import BASELINE_ROLE

    out, path = tmp_path / "baseline.md", tmp_path / "runs" / "asd.duckdb"
    out.write_text("as published\n")
    with pytest.raises(SystemExit, match="has no base or baseline run: baseline.md was not"):
        report.main(path, out)
    assert out.read_text() == "as published\n" and not path.parent.exists()  # and no database
    con = db.connect(path)  # a database with other runs only
    db.insert_det_run(con, "r1", "ft_x", "synth", 20, 0, 167, 196, "base.pt", "w.pt", 60.0)
    con.close()
    with pytest.raises(SystemExit, match="was not written"):
        report.main(path, out)
    assert out.read_text() == "as published\n"
    con = db.connect(path)
    db.insert_det_run(
        con, "r2", "ft_n20_s0", BASELINE_ROLE, 20, 0, 167, 180, "base.pt", "w.pt", 60.0
    )
    for name in ("fire hydrant", "stop sign", "parking meter"):
        db.insert_det_ap(con, "r2", "ft_n20_s0", "test", name, 0.5, 0.25)
    con.close()
    report.main(path, out)
    assert "| baseline N = 20 | 1 | 25.0 | 25.0 | 25.0 | 25.0 | – |" in out.read_text()
    assert out.read_text() in capsys.readouterr().out


def test_finetune_recipe_fixes_the_mosaic_steps():
    from agentic_synth.detector.yolo import finetune_kwargs

    small, large = finetune_kwargs(180), finetune_kwargs(900)  # 6 and 29 steps per epoch
    assert small["close_mosaic"] == 17 and large["close_mosaic"] == 3
    assert small["lr0"] == 1e-3 and small["warmup_bias_lr"] == 0.0
    agent = finetune_kwargs(316, lr0=0.0008, close_mosaic_steps=500)  # 10 steps per epoch
    assert agent["close_mosaic"] == 50 and agent["lr0"] == 0.0008
