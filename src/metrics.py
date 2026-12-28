"""Top-k ranking metrics and bootstrap helpers for single-item holdouts."""

import numpy as np


def rank_scores(scores, train, k=10):
    """Top-k items per user, excluding train items and items with no train support.

    Items outside the training catalog get a -inf score. For models whose
    reconstruction scores can be negative (SVD), leaving them at zero would
    let unseen items outrank real candidates.
    """
    n_users, _ = scores.shape
    warm = np.diff(train.tocsc().indptr) > 0
    s = np.asarray(scores, dtype=np.float32).copy()
    s[:, ~warm] = -np.inf

    indptr, indices = train.indptr, train.indices
    top = np.empty((n_users, k), dtype=np.int32)
    chunk = 512
    for start in range(0, n_users, chunk):
        stop = min(start + chunk, n_users)
        block = s[start:stop]
        for row in range(start, stop):
            block[row - start, indices[indptr[row]:indptr[row + 1]]] = -np.inf
        part = np.argpartition(-block, kth=k, axis=1)[:, :k]
        vals = np.take_along_axis(block, part, axis=1)
        order = np.argsort(-vals, axis=1)
        top[start:stop] = np.take_along_axis(part, order, axis=1)
    return top, warm


def hit_rate_at_k(top, test_items, k=10):
    return (top[:, :k] == test_items[:, None]).any(axis=1).astype(np.float64)


def ndcg_at_k(top, test_items, k=10):
    """NDCG@k with a single relevant item per user."""
    hits = top[:, :k] == test_items[:, None]
    any_hit = hits.any(axis=1)
    ranks = np.argmax(hits, axis=1) + 1.0  # 1-based rank of the hit
    return np.where(any_hit, 1.0 / np.log2(ranks + 1.0), 0.0)


def bootstrap_ci(values, n_boot=1000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return np.quantile(means, [alpha / 2, 1.0 - alpha / 2])


def paired_bootstrap_ratio_ci(a, b, n_boot=1000, seed=0, alpha=0.05):
    """CI for mean(a)/mean(b) using paired resamples of users."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    ratios = a[idx].mean(axis=1) / b[idx].mean(axis=1)
    return np.quantile(ratios, [alpha / 2, 1.0 - alpha / 2])
