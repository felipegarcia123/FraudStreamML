"""Common validation metrics and validation-only operating threshold selection."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
)

CLASS_LABELS = np.asarray([0, 1], dtype=np.int8)


def select_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Choose the threshold maximizing F1, with deterministic ties."""
    y = np.asarray(labels, dtype=np.int8)
    values = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or y.size != values.size:
        raise ValueError("labels and scores must be non-empty arrays of equal length")
    if not np.isin(y, CLASS_LABELS).all():
        raise ValueError("labels must contain only 0 and 1")
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite")
    precision, recall, thresholds = precision_recall_curve(y, values)
    if thresholds.size == 0:
        return 0.5
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2.0 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best_f1 = float(f1.max())
    tied = np.flatnonzero(np.isclose(f1, best_f1, rtol=0.0, atol=1e-12))
    best_index = max(tied, key=lambda index: (recall[index], thresholds[index]))
    return float(thresholds[best_index])


def evaluate_scores(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    recall_at_k: int,
) -> dict[str, Any]:
    """Calculate ranking, thresholded and fixed-capacity metrics from continuous scores."""
    y = np.asarray(labels, dtype=np.int8)
    values = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or y.size != values.size:
        raise ValueError("labels and scores must be non-empty arrays of equal length")
    if not np.isin(y, CLASS_LABELS).all():
        raise ValueError("labels must contain only 0 and 1")
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite")
    if recall_at_k < 1:
        raise ValueError("recall_at_k must be positive")

    positives = int(y.sum())
    prevalence = positives / int(y.size)
    threshold = select_f1_threshold(y, values)
    predictions = (values >= threshold).astype(np.int8)
    matrix = confusion_matrix(y, predictions, labels=CLASS_LABELS)
    precision = float(precision_score(y, predictions, zero_division=0))
    recall = float(recall_score(y, predictions, zero_division=0))
    k = min(recall_at_k, y.size)
    # Stable sorting makes ties deterministic; input order is snapshot source order.
    top_indices = np.argsort(-values, kind="stable")[:k]
    top_positives = int(y[top_indices].sum())
    return {
        "rows": int(y.size),
        "fraud_rows": positives,
        "prevalence": prevalence,
        "average_precision": float(average_precision_score(y, values)),
        "constant_predictor_average_precision": prevalence,
        "threshold": threshold,
        "threshold_objective": "maximum_validation_f1",
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-15),
        "confusion_matrix": {
            "labels": [0, 1],
            "rows_actual_columns_predicted": matrix.tolist(),
        },
        "recall_at_k": {
            "requested_k": recall_at_k,
            "k_used": int(k),
            "positive_rows_in_top_k": top_positives,
            "recall": top_positives / positives if positives else 0.0,
            "precision": top_positives / k if k else 0.0,
            "tie_order": "stable_source_order",
        },
    }
