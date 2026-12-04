"""Metrics for ranking, the review decision, and sampling uncertainty."""
import numpy as np
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_recall_curve, roc_auc_score,
)

THRESHOLDS = np.round(np.arange(0.10, 0.901, 0.05), 2)
MISS_COST = 5


def metrics(labels, scores, threshold):
    flags = scores >= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(labels, flags, labels=[0, 1]).ravel())
    return {
        "threshold": threshold, "ap": average_precision_score(labels, scores),
        "roc_auc": roc_auc_score(labels, scores), "brier": brier_score_loss(labels, scores),
        "precision": tp / (fp + tp) if fp + tp else 0.0,
        "recall": tp / (tp + fn), "macro_f1": f1_score(labels, flags, average="macro"),
        "accuracy": (tp + tn) / len(labels), "review_rate": (tp + fp) / len(labels),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp, "cost": MISS_COST * fn + fp,
    }


def select_threshold(labels, scores):
    table = [metrics(labels, scores, float(t)) for t in THRESHOLDS]
    choice = min(table, key=lambda row: (row["cost"], -row["threshold"]))
    return choice["threshold"], table


def bootstrap(labels, scores, threshold, repetitions=1000):
    rng = np.random.default_rng(42)
    classes = [np.flatnonzero(labels == label) for label in (0, 1)]
    sampled = []
    for _ in range(repetitions):
        sample = np.concatenate([rng.choice(ids, len(ids), replace=True) for ids in classes])
        sampled.append(metrics(labels[sample], scores[sample], threshold))
    return {
        metric: np.quantile([row[metric] for row in sampled], [0.025, 0.975]).tolist()
        for metric in ("ap", "recall", "precision", "cost")
    }


def pr_points(labels, scores):
    precision, recall, _ = precision_recall_curve(labels, scores)
    return {"precision": precision.tolist(), "recall": recall.tolist()}
