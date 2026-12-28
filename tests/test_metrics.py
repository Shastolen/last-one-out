import numpy as np
from scipy import sparse

from src.metrics import bootstrap_ci, hit_rate_at_k, ndcg_at_k, rank_scores


def test_ndcg_uses_rank_discount():
    top = np.array([[1, 2, 3], [1, 2, 3], [1, 2, 3]])
    test = np.array([1, 2, 9])
    np.testing.assert_allclose(hit_rate_at_k(top, test, k=3), [1, 1, 0])
    np.testing.assert_allclose(
        ndcg_at_k(top, test, k=3), [1.0, 1.0 / np.log2(3), 0.0]
    )


def test_rank_scores_drops_train_items_and_unseen_items():
    train = sparse.csr_matrix(
        np.array([[1, 1, 0, 0, 0], [0, 0, 1, 0, 1]], dtype=np.float32)
    )
    scores = np.array([[9, 8, 7, 100, 6], [9, 8, 7, 100, 6]], dtype=np.float32)
    top, warm = rank_scores(scores, train, k=2)
    assert warm.tolist() == [True, True, True, False, True]
    assert top[0].tolist() == [2, 4]
    assert top[1].tolist() == [0, 1]


def test_bootstrap_interval_brackets_mean():
    values = np.array([0.0, 1.0, 1.0, 1.0, 0.0])
    lo, hi = bootstrap_ci(values, n_boot=200, seed=0)
    assert lo <= values.mean() <= hi
