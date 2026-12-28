"""MovieLens 1M loading and leave-one-out split helpers."""

from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def ensure_ml1m(data_dir: Path) -> Path:
    root = Path(data_dir) / "ml-1m"
    if not (root / "ratings.dat").exists():
        archive = Path(data_dir) / "ml-1m.zip"
        archive.parent.mkdir(parents=True, exist_ok=True)
        print("downloading MovieLens 1M ...")
        urllib.request.urlretrieve(ML1M_URL, archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(data_dir)
        archive.unlink()
    return root


def load_positives(data_dir: Path = Path("data"), min_rating: int = 4):
    """Load ratings >= min_rating as implicit positives with contiguous ids."""
    root = ensure_ml1m(data_dir)
    ratings = pd.read_csv(
        root / "ratings.dat",
        sep="::",
        engine="python",
        names=["user_id", "movie_id", "rating", "timestamp"],
        encoding="latin-1",
    )
    pos = ratings[ratings["rating"] >= min_rating].copy()

    # a held-out item only makes sense if the user has something left in train
    n_pos = pos.groupby("user_id")["movie_id"].transform("size")
    pos = pos[n_pos >= 2].copy()

    pos["u"] = pd.factorize(pos["user_id"], sort=True)[0]
    pos["i"] = pd.factorize(pos["movie_id"], sort=True)[0]
    pos["order"] = np.arange(len(pos))
    return pos, int(pos["u"].nunique()), int(pos["i"].nunique())


def _pick_last_per_user(pos: pd.DataFrame, keys: np.ndarray) -> np.ndarray:
    """Return row positions of the final item per user after sorting by keys."""
    u = pos["u"].to_numpy()
    order = np.lexsort((keys, u))
    last = np.r_[u[order][1:] != u[order][:-1], True]
    return order[last]


def random_split(pos: pd.DataFrame, n_users: int, seed: int):
    """Hold out one uniformly random positive per user."""
    rng = np.random.default_rng(seed)
    test_rows = _pick_last_per_user(pos, rng.random(len(pos)))
    train_mask = np.ones(len(pos), dtype=bool)
    train_mask[test_rows] = False
    return train_mask, test_rows


def temporal_split(pos: pd.DataFrame, n_users: int, seed: int):
    """Hold out each user's last positive; break same-second ties at random.

    MovieLens timestamps have one-second resolution and users often rate
    several films in one sitting, so a plain "last row" rule would depend on
    file order. Reseeding the tie-break lets us average over that choice.
    """
    rng = np.random.default_rng(10_000 + seed)
    u = pos["u"].to_numpy()
    ts = pos["timestamp"].to_numpy()
    tie = rng.random(len(pos))
    order = np.lexsort((tie, ts, u))
    last = np.r_[u[order][1:] != u[order][:-1], True]
    test_rows = order[last]
    train_mask = np.ones(len(pos), dtype=bool)
    train_mask[test_rows] = False
    return train_mask, test_rows


def make_train(pos: pd.DataFrame, train_mask: np.ndarray, shape) -> sparse.csr_matrix:
    u = pos["u"].to_numpy()[train_mask]
    i = pos["i"].to_numpy()[train_mask]
    data = np.ones(len(u), dtype=np.float32)
    return sparse.csr_matrix((data, (u, i)), shape=shape)


def test_items_by_user(pos: pd.DataFrame, test_rows: np.ndarray, n_users: int) -> np.ndarray:
    test = np.full(n_users, -1, dtype=np.int32)
    u = pos["u"].to_numpy()
    i = pos["i"].to_numpy()
    test[u[test_rows]] = i[test_rows]
    if (test < 0).any():
        raise ValueError("some users have no test item")
    return test
