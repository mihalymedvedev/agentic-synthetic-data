"""Agreement between a binary judge and human labels: confusion counts, Cohen's kappa, ROC AUC."""

from __future__ import annotations


def confusion(pred: list[bool], truth: list[bool]) -> dict[str, int]:
    pairs = list(zip(pred, truth, strict=True))
    return {
        "tp": sum(p and t for p, t in pairs),
        "fp": sum(p and not t for p, t in pairs),
        "fn": sum(t and not p for p, t in pairs),
        "tn": sum(not p and not t for p, t in pairs),
    }


def scores(pred: list[bool], truth: list[bool]) -> dict[str, float]:
    """Accuracy, precision and recall of the positive class, and Cohen's kappa."""
    c = confusion(pred, truth)
    n = sum(c.values())
    acc = (c["tp"] + c["tn"]) / n if n else 0.0
    prec = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    rec = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    # chance agreement from the two marginals
    p_yes = ((c["tp"] + c["fp"]) / n) * ((c["tp"] + c["fn"]) / n) if n else 0.0
    p_no = ((c["fn"] + c["tn"]) / n) * ((c["fp"] + c["tn"]) / n) if n else 0.0
    pe = p_yes + p_no
    kappa = (acc - pe) / (1 - pe) if pe < 1 else 0.0
    return {"accuracy": acc, "precision": prec, "recall": rec, "kappa": kappa} | c


def auc(score: list[float], truth: list[bool]) -> float:
    """ROC AUC: the chance that a random positive scores above a random negative (ties 0.5)."""
    pos = [s for s, t in zip(score, truth, strict=True) if t]
    neg = [s for s, t in zip(score, truth, strict=True) if not t]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))
