import math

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


def test_finetune_recipe_fixes_the_mosaic_steps():
    from agentic_synth.detector.yolo import finetune_kwargs

    small, large = finetune_kwargs(180), finetune_kwargs(900)  # 6 and 29 steps per epoch
    assert small["close_mosaic"] == 17 and large["close_mosaic"] == 3
    assert small["lr0"] == 1e-3 and small["warmup_bias_lr"] == 0.0
    agent = finetune_kwargs(316, lr0=0.0008, close_mosaic_steps=500)  # 10 steps per epoch
    assert agent["close_mosaic"] == 50 and agent["lr0"] == 0.0008
