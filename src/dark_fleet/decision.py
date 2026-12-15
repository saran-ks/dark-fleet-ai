"""Macro-F1 decision layer and decision-level ensembling.

A probabilistic classifier's argmax maximises accuracy, not Macro-F1. The decision layer multiplies the
class probabilities by one positive weight per class and takes the argmax of the product. The weights
were fitted on out-of-fold predictions (bagged coordinate ascent on Macro-F1); here they are applied.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .constants import CLASSES, N_CLASSES


def _check_scores(scores: np.ndarray, name: str = "probabilities") -> np.ndarray:
    a = np.asarray(scores, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != N_CLASSES:
        raise ValueError(f"{name} must have shape (n, {N_CLASSES}); got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contain NaN or infinite values")
    if (a < 0).any():
        raise ValueError(f"{name} contain negative values")
    return a


def _check_weights(weights: Sequence[float] | np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (N_CLASSES,):
        raise ValueError(f"decision weights must have shape ({N_CLASSES},); got {w.shape}")
    if not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("decision weights must be finite and strictly positive")
    return w


def normalise_rows(scores: np.ndarray) -> np.ndarray:
    """Scale each row to sum to one. Rows must have a positive sum."""
    a = _check_scores(scores, "scores")
    s = a.sum(1, keepdims=True)
    if (s <= 0).any():
        raise ValueError("every row must have a positive sum")
    return a / s


def decide(proba: np.ndarray, weights: Sequence[float] | np.ndarray) -> np.ndarray:
    """Class indices ``argmax_c(proba[:, c] * weights[c])``. Ties go to the lower class index."""
    return (_check_scores(proba) * _check_weights(weights)).argmax(1)


def decided_proba(proba: np.ndarray, weights: Sequence[float] | np.ndarray) -> np.ndarray:
    """Row-normalised decided scores ``Q = rownorm(proba * weights)``.

    ``argmax(Q)`` equals :func:`decide`; ``Q`` is the quantity that ensemble members contribute.
    """
    return normalise_rows(_check_scores(proba) * _check_weights(weights))


def decision_level_ensemble(
    member_proba: Sequence[np.ndarray],
    member_weights: Sequence[Sequence[float] | np.ndarray],
    family_weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Combine several pipelines at decision level and return class indices.

    Each member contributes ``Q_k = rownorm(proba_k * weights_k)`` computed with its *own* decision
    weights; the label is ``argmax(sum_k family_weight_k * Q_k)``. Equal family weights (the default)
    are what the full ensemble uses. Members must share row order.
    """
    if len(member_proba) == 0 or len(member_proba) != len(member_weights):
        raise ValueError("need one weight vector per member and at least one member")
    fw = np.full(len(member_proba), 1.0 / len(member_proba)) if family_weights is None else np.asarray(family_weights, float)
    if fw.shape != (len(member_proba),) or (fw < 0).any() or fw.sum() <= 0:
        raise ValueError("family_weights must be non-negative, one per member, with a positive sum")
    n = np.asarray(member_proba[0]).shape[0]
    acc = np.zeros((n, N_CLASSES))
    for p, w, f in zip(member_proba, member_weights, fw):
        q = decided_proba(p, w)
        if q.shape[0] != n:
            raise ValueError("all members must have the same number of rows")
        acc += f * q
    return acc.argmax(1)


def labels_from_indices(idx: np.ndarray) -> np.ndarray:
    """Map class indices to class names."""
    return np.asarray(CLASSES)[np.asarray(idx)]


def macro_f1(y_true: Sequence[int] | np.ndarray, y_pred: Sequence[int] | np.ndarray, n_classes: int = N_CLASSES) -> float:
    """Unweighted mean of per-class F1 over all ``n_classes`` classes.

    A class absent from both ``y_true`` and ``y_pred`` scores 0, as in a fixed-label Macro-F1.
    """
    t, p = np.asarray(y_true), np.asarray(y_pred)
    if t.shape != p.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    f1 = np.zeros(n_classes)
    for c in range(n_classes):
        tp = np.sum((t == c) & (p == c))
        denom = np.sum(t == c) + np.sum(p == c)
        f1[c] = 2 * tp / denom if denom else 0.0
    return float(f1.mean())
