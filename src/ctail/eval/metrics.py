"""Task metrics: top-1, macro accuracy, head/mid/tail accuracy, worst-group accuracy."""

from __future__ import annotations

import numpy as np

from ctail.data.cifar100_lt import class_groups


def top1(labels: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.asarray(labels) == np.asarray(pred)))


def per_class_accuracy(labels: np.ndarray, pred: np.ndarray, num_classes: int) -> np.ndarray:
    y, p = np.asarray(labels), np.asarray(pred)
    correct = np.bincount(y[p == y], minlength=num_classes)
    total = np.bincount(y, minlength=num_classes)
    return np.divide(correct, total, out=np.full(num_classes, np.nan), where=total > 0)


def macro_accuracy(labels: np.ndarray, pred: np.ndarray, num_classes: int) -> float:
    return float(np.nanmean(per_class_accuracy(labels, pred, num_classes)))


def group_accuracy(labels: np.ndarray, pred: np.ndarray, num_classes: int = 100) -> dict[str, float]:
    """Macro accuracy within head / mid / tail classes (fixed class sets, see `class_groups`)."""
    acc = per_class_accuracy(labels, pred, num_classes)
    return {f"acc_{name}": float(np.nanmean(acc[classes])) for name, classes in class_groups(num_classes).items()}


def worst_group_accuracy(labels: np.ndarray, pred: np.ndarray, groups: np.ndarray) -> float:
    """Minimum accuracy over groups (e.g. the 4 Waterbirds label × background groups)."""
    y, p, g = np.asarray(labels), np.asarray(pred), np.asarray(groups)
    return float(min(np.mean(p[g == k] == y[g == k]) for k in np.unique(g)))


def task_metrics(labels: np.ndarray, pred: np.ndarray, num_classes: int = 100) -> dict[str, float]:
    return {"top1": top1(labels, pred), "macro_acc": macro_accuracy(labels, pred, num_classes),
            **group_accuracy(labels, pred, num_classes)}


__all__ = ["group_accuracy", "macro_accuracy", "per_class_accuracy", "task_metrics", "top1", "worst_group_accuracy"]
