import math

import pytest

from agentic_synth.metrics import auc, scores


def test_scores_and_kappa():
    pred = [True, True, True, False, False, False, True, False]
    truth = [True, True, False, False, False, True, True, False]
    s = scores(pred, truth)
    assert (s["tp"], s["fp"], s["fn"], s["tn"]) == (3, 1, 1, 3)
    assert s["accuracy"] == 0.75 and s["precision"] == 0.75 and s["recall"] == 0.75
    assert s["kappa"] == pytest.approx(0.5)  # chance agreement 0.5
    assert scores([True] * 4, [True, True, False, False])["kappa"] == 0.0  # always yes


def test_auc():
    assert auc([0.9, 0.8, 0.3, 0.1], [True, True, False, False]) == 1.0
    assert auc([0.5, 0.5], [True, False]) == 0.5
    assert math.isnan(auc([0.5], [True]))
