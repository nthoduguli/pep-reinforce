"""Summary statistics for a set of final peptides.

Diversity is here because a high mean score from one repeated peptide is not a
success -- mode collapse has to be visible in the numbers.
"""

from __future__ import annotations

import numpy as np


def success_rate(scores: np.ndarray, threshold: float = 0.75) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    return float((scores > threshold).mean()) if scores.size else float("nan")


def unique_fraction(peptides: list[str]) -> float:
    return len(set(peptides)) / len(peptides) if peptides else float("nan")


def mean_pairwise_hamming(peptides: list[str], max_pairs: int = 20000) -> float:
    """Mean Hamming distance over all unordered pairs.

    Subsamples pairs above `max_pairs` so this stays cheap for large pools.
    """
    n = len(peptides)
    if n < 2:
        return float("nan")
    arr = np.frombuffer("".join(peptides).encode(), dtype=np.uint8).reshape(n, -1)
    n_pairs = n * (n - 1) // 2
    if n_pairs <= max_pairs:
        i, j = np.triu_indices(n, k=1)
    else:
        rng = np.random.default_rng(0)  # fixed: a diagnostic, not part of training
        i = rng.integers(0, n, size=max_pairs)
        j = rng.integers(0, n, size=max_pairs)
        keep = i != j
        i, j = i[keep], j[keep]
    return float((arr[i] != arr[j]).sum(axis=1).mean())


def summarize(
    peptides: list[str], scores: np.ndarray, threshold: float = 0.75
) -> dict[str, float]:
    scores = np.asarray(scores, dtype=np.float64)
    return {
        "n": len(peptides),
        "mean_score": float(scores.mean()),
        "median_score": float(np.median(scores)),
        "max_score": float(scores.max()),
        "success_rate": success_rate(scores, threshold),
        "unique_fraction": unique_fraction(peptides),
        "mean_pairwise_hamming": mean_pairwise_hamming(peptides),
    }
