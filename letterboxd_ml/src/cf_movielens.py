"""Collaborative filtering item factors trained via double-centered SVD on MovieLens 32M."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

from src.config import Settings, get_settings

MOVIELENS_32M_URL = "https://files.grouplens.org/datasets/movielens/ml-32m.zip"

_CF_CACHE: dict[str, dict[str, Any]] = {}


def get_movielens_zip_path(settings: Settings | None = None) -> Path:
    cfg = settings or get_settings()
    return cfg.data_dir / "movielens" / "ml-32m.zip"


def get_movielens_factors_path(settings: Settings | None = None) -> Path:
    cfg = settings or get_settings()
    return cfg.data_dir / "movielens_factors.npz"


def build_movielens_factors(
    settings: Settings | None = None,
    min_movie_ratings: int = 10,
    min_user_ratings: int = 5,
    n_factors: int = 64,
    force: bool = False,
) -> dict[str, Any]:
    """Train 64-dim double-centered SVD item factors from MovieLens 32M and cache to .npz."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()
    out_path = get_movielens_factors_path(cfg)
    zip_path = get_movielens_zip_path(cfg)

    if not force and out_path.exists():
        data = np.load(out_path, allow_pickle=False)
        return {
            "path": str(out_path),
            "n_items": int(data["factors"].shape[0]),
            "n_factors": int(data["factors"].shape[1]),
            "cached": True,
        }

    if not zip_path.exists():
        raise FileNotFoundError(
            f"MovieLens archive not found at {zip_path}. "
            f"Download {MOVIELENS_32M_URL} to {zip_path}."
        )

    with zipfile.ZipFile(zip_path) as zf:
        links = pd.read_csv(zf.open("ml-32m/links.csv"))
        ratings = pd.read_csv(
            zf.open("ml-32m/ratings.csv"),
            usecols=["userId", "movieId", "rating"],
            dtype={"userId": np.int32, "movieId": np.int32, "rating": np.float32},
        )

    # Filter sparse tail items/users to focus SVD on meaningful co-rating structure
    m_counts = ratings["movieId"].value_counts()
    keep_movies = set(m_counts[m_counts >= min_movie_ratings].index.tolist())
    ratings = ratings[ratings["movieId"].isin(keep_movies)]

    u_counts = ratings["userId"].value_counts()
    keep_users = set(u_counts[u_counts >= min_user_ratings].index.tolist())
    ratings = ratings[ratings["userId"].isin(keep_users)].reset_index(drop=True)

    # Remap contiguous indices
    u_codes, _ = pd.factorize(ratings["userId"], sort=False)
    m_codes, m_unique = pd.factorize(ratings["movieId"], sort=False)
    n_users = int(u_codes.max()) + 1
    n_items = len(m_unique)
    r_vals = ratings["rating"].to_numpy(dtype=np.float64)

    # Double-centered residuals: r_{u,i} - (mu + b_i + b_u)
    mu = float(np.mean(r_vals))
    item_sum = np.bincount(m_codes, weights=r_vals - mu, minlength=n_items)
    item_cnt = np.bincount(m_codes, minlength=n_items)
    b_i = item_sum / (item_cnt + 10.0)

    user_sum = np.bincount(u_codes, weights=r_vals - mu - b_i[m_codes], minlength=n_users)
    user_cnt = np.bincount(u_codes, minlength=n_users)
    b_u = user_sum / (user_cnt + 5.0)

    residuals = (r_vals - (mu + b_i[m_codes] + b_u[u_codes])).astype(np.float32)

    mat = csr_matrix((residuals, (u_codes, m_codes)), shape=(n_users, n_items), dtype=np.float32)
    k_eff = min(n_factors, min(n_users, n_items) - 1)
    _, s, vt = svds(mat, k=k_eff)

    # Sort singular components descending and weight by sqrt(s)
    order = np.argsort(-s)
    s_sorted = np.maximum(s[order], 0.0)
    vt_sorted = vt[order, :]
    item_factors = (vt_sorted.T * np.sqrt(s_sorted)).astype(np.float32)

    # Map movieId -> (tmdb_id, imdb_id)
    links_clean = links.drop_duplicates(subset=["movieId"]).set_index("movieId")
    tmdb_ids = np.full(n_items, -1, dtype=np.int64)
    imdb_ids = np.empty(n_items, dtype="<U16")
    ml_mean = (item_sum / np.maximum(item_cnt, 1) + mu).astype(np.float32)

    for idx, mid in enumerate(m_unique.tolist()):
        if mid in links_clean.index:
            row = links_clean.loc[mid]
            tid = row["tmdbId"]
            iid = row["imdbId"]
            if pd.notna(tid):
                tmdb_ids[idx] = int(tid)
            imdb_ids[idx] = f"tt{int(iid):07d}" if pd.notna(iid) else ""
        else:
            imdb_ids[idx] = ""

    # Keep only rows that map to TMDB or IMDb
    valid = (tmdb_ids > 0) | (imdb_ids != "")
    np.savez_compressed(
        out_path,
        factors=item_factors[valid],
        tmdb_ids=tmdb_ids[valid],
        imdb_ids=imdb_ids[valid],
        ml_mean=ml_mean[valid],
        ml_count=item_cnt[valid].astype(np.int32),
        ml_bias=b_i[valid].astype(np.float32),
        global_mean=np.array([mu], dtype=np.float32),
    )
    _CF_CACHE.pop(str(out_path), None)
    return {
        "path": str(out_path),
        "n_ratings_used": int(len(r_vals)),
        "n_users": n_users,
        "n_items": int(valid.sum()),
        "n_factors": int(k_eff),
        "cached": False,
    }


def load_movielens_lookup(settings: Settings | None = None) -> dict[str, Any] | None:
    """Load cached MovieLens item factor lookup maps keyed by tmdb_id and imdb_id."""
    cfg = settings or get_settings()
    path = get_movielens_factors_path(cfg)
    if not path.exists():
        return None
    key = f"{path}:{path.stat().st_mtime}"
    if key in _CF_CACHE:
        return _CF_CACHE[key]

    data = np.load(path, allow_pickle=False)
    factors = data["factors"].astype(np.float32)
    norms = np.linalg.norm(factors, axis=1, keepdims=True)
    norm_factors = np.where(norms > 1e-8, factors / np.where(norms > 1e-8, norms, 1.0), 0.0).astype(
        np.float32
    )

    by_tmdb: dict[int, int] = {}
    for idx, tid in enumerate(data["tmdb_ids"].tolist()):
        if tid > 0 and tid not in by_tmdb:
            by_tmdb[int(tid)] = idx

    by_imdb: dict[str, int] = {}
    for idx, iid in enumerate(data["imdb_ids"].tolist()):
        s = str(iid).strip()
        if s and s not in by_imdb:
            by_imdb[s] = idx

    lookup = {
        "factors": factors,
        "norm_factors": norm_factors,
        "tmdb_ids": data["tmdb_ids"].astype(np.int64),
        "by_tmdb": by_tmdb,
        "by_imdb": by_imdb,
        "ml_mean": data["ml_mean"].astype(np.float32),
        "ml_count": data["ml_count"].astype(np.int32),
        "ml_bias": data["ml_bias"].astype(np.float32),
    }
    _CF_CACHE.clear()
    _CF_CACHE[key] = lookup
    return lookup


def retrieve_cf_candidate_tmdb_ids(
    ratings_df: pd.DataFrame,
    excluded_tmdb_ids: set[int],
    top_n: int = 200,
    min_ml_votes: int = 40,
    settings: Settings | None = None,
) -> list[int]:
    """Retrieve unseen TMDB movie IDs via MovieLens 32M collaborative-filtering taste projection.

    This recall channel bypasses TMDB's vote_average >= 7.1 gate, surfacing polarizing, cult,
    and international films loved by users with matching rating patterns.
    """
    lookup = load_movielens_lookup(settings)
    if lookup is None or ratings_df.empty or "tmdb_id" not in ratings_df.columns:
        return []

    norm_factors = lookup["norm_factors"]
    by_tmdb = lookup["by_tmdb"]
    by_imdb = lookup["by_imdb"]
    ml_count = lookup["ml_count"]
    ml_bias = lookup["ml_bias"]
    tmdb_ids = lookup["tmdb_ids"]

    matched_idx: list[int] = []
    matched_y: list[float] = []
    for _, row in ratings_df.iterrows():
        if str(row.get("media_type") or "movie") != "movie":
            continue
        rating = row.get("Rating")
        if pd.isna(rating):
            continue
        pos: int | None = None
        tid = row.get("tmdb_id")
        if pd.notna(tid):
            pos = by_tmdb.get(int(tid))
        if pos is None:
            iid = str(row.get("imdb_id") or "").strip()
            if iid:
                pos = by_imdb.get(iid)
        if pos is not None:
            matched_idx.append(pos)
            # Give liked favorites extra pull in the CF taste vector
            boost = 0.35 if bool(row.get("is_liked", False)) else 0.0
            matched_y.append(float(rating) + boost)

    if len(matched_idx) < 10:
        return []

    y_arr = np.asarray(matched_y, dtype=np.float64)
    y_centered = y_arr - float(np.mean(y_arr))
    X_u = norm_factors[matched_idx].astype(np.float64)
    # Closed-form Ridge user profile on L2-normalized CF factors
    dim = X_u.shape[1]
    user_vec = np.linalg.solve(X_u.T @ X_u + 12.0 * np.eye(dim), X_u.T @ y_centered)
    scores = (norm_factors @ user_vec.astype(np.float32)) + 0.15 * ml_bias

    eligible = (tmdb_ids > 0) & (ml_count >= int(min_ml_votes))
    order = np.argsort(-scores)
    out: list[int] = []
    seen: set[int] = set(excluded_tmdb_ids)
    for pos in order:
        if not eligible[pos]:
            continue
        tid = int(tmdb_ids[pos])
        if tid in seen:
            continue
        seen.add(tid)
        out.append(tid)
        if len(out) >= top_n:
            break
    return out


def attach_cf_features_to_df(
    df: pd.DataFrame,
    settings: Settings | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Look up MovieLens CF item factors & stats for each row in df.

    Returns `(meta_df, cf_factors_matrix)` where `meta_df` has `cf_missing`,
    `cf_ml_mean`, `cf_ml_log_votes`, and `cf_ml_bias`.
    """
    n = len(df)
    lookup = load_movielens_lookup(settings)
    if lookup is None or n == 0:
        dim = int(lookup["factors"].shape[1]) if lookup is not None else 64
        meta = pd.DataFrame(
            {
                "cf_missing": np.ones(n, dtype=float),
                "cf_ml_mean": np.full(n, np.nan, dtype=float),
                "cf_ml_log_votes": np.zeros(n, dtype=float),
                "cf_ml_bias": np.zeros(n, dtype=float),
            },
            index=df.index,
        )
        return meta, np.zeros((n, dim), dtype=np.float32)

    factors = lookup["factors"]
    dim = int(factors.shape[1])
    by_tmdb = lookup["by_tmdb"]
    by_imdb = lookup["by_imdb"]
    ml_mean_arr = lookup["ml_mean"]
    ml_cnt_arr = lookup["ml_count"]
    ml_bias_arr = lookup["ml_bias"]

    cf_mat = np.zeros((n, dim), dtype=np.float32)
    cf_missing = np.ones(n, dtype=float)
    cf_ml_mean = np.full(n, np.nan, dtype=float)
    cf_ml_log_votes = np.zeros(n, dtype=float)
    cf_ml_bias = np.zeros(n, dtype=float)

    media_types = (
        df["media_type"].astype(str).tolist()
        if "media_type" in df.columns
        else ["movie"] * n
    )
    tmdb_col = df["tmdb_id"].tolist() if "tmdb_id" in df.columns else [None] * n
    imdb_col = df["imdb_id"].tolist() if "imdb_id" in df.columns else [""] * n

    for i in range(n):
        if media_types[i] != "movie":
            continue
        pos: int | None = None
        tid = tmdb_col[i]
        if tid is not None and pd.notna(tid):
            pos = by_tmdb.get(int(tid))
        if pos is None:
            iid = str(imdb_col[i] or "").strip()
            if iid:
                pos = by_imdb.get(iid)
        if pos is not None:
            cf_mat[i] = factors[pos]
            cf_missing[i] = 0.0
            cf_ml_mean[i] = float(ml_mean_arr[pos])
            cf_ml_log_votes[i] = float(np.log1p(ml_cnt_arr[pos]))
            cf_ml_bias[i] = float(ml_bias_arr[pos])

    meta = pd.DataFrame(
        {
            "cf_missing": cf_missing,
            "cf_ml_mean": cf_ml_mean,
            "cf_ml_log_votes": cf_ml_log_votes,
            "cf_ml_bias": cf_ml_bias,
        },
        index=df.index,
    )
    return meta, cf_mat
