"""Four scoring models, all returning a dense user x item score matrix."""

import numpy as np
from implicit.als import AlternatingLeastSquares
from sklearn.decomposition import TruncatedSVD


def popularity_scores(train, seed=None):
    counts = np.asarray(train.sum(axis=0)).ravel().astype(np.float32)
    return np.tile(counts, (train.shape[0], 1))


def itemknn_scores(train, seed=None, k=100):
    """Item-item cosine similarity on the binary user-item matrix."""
    X = train.astype(np.float32)
    norms = np.sqrt(np.asarray(X.power(2).sum(axis=0)).ravel()).astype(np.float32)
    norms[norms == 0] = 1.0
    Xn = X.multiply(1.0 / norms).tocsr()
    sim = (Xn.T @ Xn).toarray().astype(np.float32)
    np.fill_diagonal(sim, 0.0)

    # keep only the k strongest neighbours for every item
    idx = np.argpartition(-sim, kth=k, axis=1)[:, :k]
    keep = np.zeros_like(sim, dtype=bool)
    np.put_along_axis(keep, idx, True, axis=1)
    sim *= keep

    return np.asarray(X @ sim, dtype=np.float32)


def puresvd_scores(train, seed=0, factors=64):
    svd = TruncatedSVD(n_components=factors, n_iter=7, random_state=seed)
    user_proj = svd.fit_transform(train)
    return ((user_proj * svd.singular_values_) @ svd.components_).astype(np.float32)


def als_scores(train, seed=0, factors=64, alpha=10.0, reg=0.01, iterations=15):
    model = AlternatingLeastSquares(
        factors=factors,
        regularization=reg,
        alpha=alpha,
        iterations=iterations,
        random_state=seed,
        use_gpu=False,
    )
    model.fit(train, show_progress=False)
    return np.asarray(model.user_factors @ model.item_factors.T, dtype=np.float32)


MODELS = {
    "popularity": popularity_scores,
    "itemknn": itemknn_scores,
    "puresvd": puresvd_scores,
    "als": als_scores,
}
