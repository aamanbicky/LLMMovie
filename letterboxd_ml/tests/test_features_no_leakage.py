"""Tests for leak-free SmoothedTargetEncoder and PCA inside sklearn Pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import (
    SmoothedTargetEncoder,
    TasteKNNTransformer,
    build_feature_matrix_df,
    get_transformed_feature_names,
    make_preprocessor,
)


def test_smoothed_target_encoder_no_leakage_and_unseen_handling() -> None:
    X_train = pd.DataFrame(
        {
            "directors": [["DirA"], ["DirA"], ["DirB"], []],
            "keywords": [["k1", "k2"], ["k1"], ["k3"], []],
        }
    )
    y_train = np.array([5.0, 4.0, 2.0, 3.0])

    enc = SmoothedTargetEncoder(col="directors", m=5.0)
    enc.fit(X_train, y_train)

    assert np.isclose(enc.global_mean_, 3.5)
    # DirA: (9.0 + 5 * 3.5) / (2 + 5) = 26.5 / 7
    expected_dir_a = (9.0 + 5.0 * 3.5) / 7.0

    X_test = pd.DataFrame(
        {
            "directors": [["DirA"], ["UnseenDirector"], []],
            "keywords": [["k1"], ["unseen_kw"], []],
        }
    )
    out = enc.transform(X_test)
    assert out.shape == (3, 1)
    assert np.isclose(out[0, 0], expected_dir_a)
    assert np.isclose(out[1, 0], enc.global_mean_)
    assert np.isclose(out[2, 0], enc.global_mean_)
    assert not np.isnan(out).any()


def test_preprocessor_handles_missing_and_unseen_without_nans() -> None:
    rng = np.random.default_rng(42)
    n = 30
    df = pd.DataFrame(
        {
            "release_year": [2020.0 if i % 5 != 0 else np.nan for i in range(n)],
            "runtime_min": [120.0 if i % 4 != 0 else np.nan for i in range(n)],
            "vote_average": [7.5] * n,
            "vote_count": [1000] * n,
            "popularity": [25.0] * n,
            "media_type": ["movie" if i % 3 != 0 else "tv" for i in range(n)],
            "genres": [["Sci-Fi & Fantasy", "Drama"] for _ in range(n)],
            "keywords": [[f"kw_{i % 3}"] for i in range(n)],
            "directors": [[f"dir_{i % 4}"] for i in range(n)],
            "production_countries": [["US"] for _ in range(n)],
            "original_language": ["en"] * n,
            "overview": ["Some overview text"] * n,
        }
    )
    emb = rng.normal(size=(n, 384)).astype(np.float32)
    X = build_feature_matrix_df(df, emb)
    y = rng.uniform(2.0, 5.0, size=n)

    pre = make_preprocessor(emb_dim=384, pca_dim=8, random_seed=42)
    X_train_t = pre.fit_transform(X.iloc[:20], y[:20])
    X_test_t = pre.transform(X.iloc[20:])

    assert X_train_t.shape[0] == 20
    assert X_test_t.shape[0] == 10
    assert not np.isnan(X_train_t).any()
    assert not np.isnan(X_test_t).any()

    names = get_transformed_feature_names(pre)
    assert len(names) == X_train_t.shape[1]
    assert "taste_knn_rating" in names
    assert "imdb_missing" in names


def test_crossfitted_target_encoder_excludes_own_label() -> None:
    # Each row has a unique director; in fit_transform no row should ever see its own label.
    n = 20
    X_train = pd.DataFrame({"directors": [[f"UniqueDir_{i}"] for i in range(n)]})
    y_train = np.linspace(1.0, 5.0, n)

    enc = SmoothedTargetEncoder(col="directors", m=1.0, cv=5, random_state=42)
    out = enc.fit_transform(X_train, y_train)
    assert out.shape == (n, 1)
    # Since every director appears only once, out-of-fold encoding must never equal own-label shrinkage
    for i in range(n):
        leaky_val = (y_train[i] + 1.0 * float(np.mean(y_train))) / 2.0
        assert abs(out[i, 0] - leaky_val) > 1e-3 or abs(y_train[i] - float(np.mean(y_train))) < 1e-3


def test_taste_knn_transformer_loo_excludes_self() -> None:
    # Two identical pairs: [1,0,...] rated 5.0 vs 1.0; LOO must not include self-match
    emb = np.zeros((10, 16), dtype=np.float32)
    emb[:5, 0] = 1.0
    emb[5:, 1] = 1.0
    y = np.array([5.0, 1.0, 1.0, 1.0, 1.0, 4.5, 4.5, 4.5, 4.5, 4.5])

    knn = TasteKNNTransformer(emb_dim=16, k=4, top_m=2, power=4.0)
    out = knn.fit_transform(emb, y)
    assert out.shape == (10, 4)
    assert not np.isnan(out).any()
    # Row 0 (rated 5.0) only has four neighbors in group 0 (all rated 1.0), so LOO knn_rating must be ~1.0
    assert out[0, 0] < 1.5
