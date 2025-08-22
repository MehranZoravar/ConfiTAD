# src/conformal_utils.py
from __future__ import annotations

import numpy as np
from sklearn.metrics.pairwise import cosine_distances, euclidean_distances

__all__ = [
    "pairwise",
    "knn_scores",
    "fit_threshold",
    "p_values_from_scores",
    "vote",
]

# ---------- Distances & kNN scores ----------

def pairwise(A: np.ndarray, B: np.ndarray, metric: str = "cosine") -> np.ndarray:
    """
    Pairwise distances between rows of A (N x d) and B (M x d).
    metric: "cosine" or "euclidean".
    """
    if A.size == 0 or B.size == 0:
        return np.empty((A.shape[0], B.shape[0]))
    if metric == "cosine":
        return cosine_distances(A, B)
    if metric == "euclidean":
        return euclidean_distances(A, B)
    raise ValueError(f"Unknown metric: {metric}")

def knn_scores(Q: np.ndarray, R: np.ndarray, k: int = 1, metric: str = "cosine") -> np.ndarray:
    """
    Nonconformity score = mean distance from each query in Q to its k nearest neighbors in R.
    With k=1, this is exactly your original "min distance to train features".
    Shapes: Q [Nq, d], R [Nr, d]  -> returns [Nq]
    """
    if Q.size == 0 or R.size == 0:
        return np.array([])
    D = pairwise(Q, R, metric=metric)                  # [Nq, Nr]
    k = max(1, min(k, D.shape[1]))
    # Take k smallest distances per row (without full sort for speed)
    idx = np.argpartition(D, kth=range(k), axis=1)[:, :k]
    rows = np.arange(D.shape[0])[:, None]
    knn = D[rows, idx]                                  # [Nq, k]
    return knn.mean(axis=1)

def fit_threshold(calib_scores: np.ndarray, alpha: float) -> float:
    """
    Finite-sample conformal threshold at quantile (1 - alpha).
    Uses 'higher' quantile to preserve coverage.
    """
    if calib_scores.size == 0:
        return float("inf")
    try:
        # numpy >= 1.22
        return float(np.quantile(calib_scores, 1.0 - alpha, method="higher"))
    except TypeError:
        # numpy < 1.22 fallback
        return float(np.quantile(calib_scores, 1.0 - alpha, interpolation="higher"))

# ---------- Conformal p-values & voting ----------

def p_values_from_scores(test_scores: np.ndarray, calib_scores: np.ndarray) -> np.ndarray:
    """
    Conformal p-values for larger-is-more-anomalous scores:
    p = ( #{calib >= s} + 1 ) / (n_calib + 1)
    Uses binary search on sorted calib scores for speed.
    """
    if test_scores.size == 0:
        return np.array([])
    calib_sorted = np.sort(calib_scores)
    n = calib_sorted.shape[0]
    idxs = np.searchsorted(calib_sorted, test_scores, side="left")  # first idx where calib >= s
    counts = n - idxs
    return (counts + 1) / (n + 1)

def vote(pred_matrix: np.ndarray, mode: str = "majority", weights=None, tie_breaker: str = "positive_if_any") -> np.ndarray:
    """
    pred_matrix: [n_models, n_samples] with entries {0,1}
    mode: "majority" | "weighted"
    weights: optional per-model weights for 'weighted' mode
    tie_breaker:
      - "negative": ties -> 0
      - "positive_if_any": ties -> 1 if any model votes positive
    """
    if pred_matrix.size == 0:
        return np.array([])

    mode = (mode or "majority").lower()
    if mode == "weighted":
        if weights is None:
            weights = np.ones((pred_matrix.shape[0],), dtype=float)
        w = np.asarray(weights, dtype=float).reshape(-1, 1)  # [M,1]
        scores = (pred_matrix * w).sum(axis=0)                # [N]
        half = 0.5 * float(w.sum())
        ens = (scores > half).astype(int)
        ties = (scores == half)
    else:
        votes = pred_matrix.sum(axis=0)                       # [N]
        half = 0.5 * pred_matrix.shape[0]
        ens = (votes > half).astype(int)
        ties = (votes == half)

    if ties.any():
        if tie_breaker == "negative":
            ens[ties] = 0
        else:  # positive_if_any
            ens[ties] = (pred_matrix[:, ties].any(axis=0)).astype(int)
    return ens
