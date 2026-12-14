"""Tests for Phase 3: MovieLens CF factors, recency sample weights, dismissal learning, and ranking."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, Ridge

from src.cf_movielens import attach_cf_features_to_df, build_movielens_factors
from src.config import Settings, get_settings
from src.features import CollaborativeTasteTransformer
from src.feedback import load_dismissed_records, record_feedback
from src.recommend import _compute_dismissal_penalties
from src.train import SampleWeightPipeline, WeightedBlendRegressor, optimize_ranking_weight


def _temp_cfg(tmp_path: Path) -> Settings:
    base = get_settings()
    cfg = Settings(
        letterboxd_dir=base.letterboxd_dir,
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        plots_dir=tmp_path / "outputs" / "plots",
        tmdb_api_key="",
    )
    cfg.ensure_dirs()
    return cfg


def test_movielens_factors_build_and_attach(tmp_path: Path) -> None:
    cfg = _temp_cfg(tmp_path)
    ml_dir = cfg.data_dir / "movielens"
    ml_dir.mkdir(parents=True, exist_ok=True)
    zip_path = ml_dir / "ml-32m.zip"

    # Create synthetic MovieLens archive with 10 users x 6 movies
    rng = np.random.default_rng(42)
    rows = []
    for u in range(1, 16):
        for m in range(1, 7):
            rows.append({"userId": u, "movieId": m, "rating": float(rng.choice([2.5, 3.5, 4.5, 5.0]))})
    links_df = pd.DataFrame(
        {
            "movieId": [1, 2, 3, 4, 5, 6],
            "imdbId": [111111, 222222, 333333, 444444, 555555, 666666],
            "tmdbId": [101, 102, 103, 104, 105, 106],
        }
    )
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("ml-32m/links.csv", links_df.to_csv(index=False))
        zf.writestr("ml-32m/ratings.csv", pd.DataFrame(rows).to_csv(index=False))

    res = build_movielens_factors(cfg, min_movie_ratings=3, min_user_ratings=3, n_factors=4, force=True)
    assert res["n_items"] == 6
    assert res["n_factors"] == 4

    df = pd.DataFrame(
        {
            "tmdb_id": [101, 999999, 102],
            "imdb_id": ["tt0111111", "tt0222222", "tt0000000"],
            "media_type": ["movie", "movie", "tv"],  # row 1 matches by IMDb fallback; row 2 is TV -> excluded
        }
    )
    meta, mat = attach_cf_features_to_df(df, settings=cfg)
    assert mat.shape == (3, 4)
    assert meta.loc[0, "cf_missing"] == 0.0
    assert meta.loc[1, "cf_missing"] == 0.0
    assert meta.loc[2, "cf_missing"] == 1.0
    assert np.allclose(mat[2], 0.0)


def test_collaborative_taste_transformer_no_leakage_and_missing() -> None:
    rng = np.random.default_rng(9)
    n = 30
    cf_mat = rng.normal(size=(n, 16))
    # Mark last 5 rows as missing CF (zero vectors)
    cf_mat[-5:] = 0.0
    y = np.linspace(2.0, 5.0, n)

    tr = CollaborativeTasteTransformer(cf_dim=16, k=10, alpha=10.0, cv=5, random_state=42)
    out_tr = tr.fit_transform(cf_mat, y)
    assert out_tr.shape == (n, 5)
    assert not np.isnan(out_tr).any()
    # Missing-CF rows get exact fallback global mean and 0.0 similarities
    assert np.allclose(out_tr[-5:, 0], np.mean(y))
    assert np.allclose(out_tr[-5:, 2:], 0.0)

    out_te = tr.transform(cf_mat[:5])
    assert out_te.shape == (5, 5)
    assert not np.isnan(out_te).any()


def test_recency_weights_and_ranking_optimization() -> None:
    rng = np.random.default_rng(11)
    X = pd.DataFrame({"f1": rng.normal(size=40), "f2": rng.normal(size=40)})
    y_reg = 3.5 + 0.5 * X["f1"].to_numpy() + rng.normal(0, 0.2, size=40)
    y_clf = (y_reg >= 4.0).astype(int)
    sw = np.where(np.arange(40) >= 30, 2.0, 1.0)

    pipe_a = SampleWeightPipeline([("model", Ridge(alpha=1.0))])
    pipe_b = SampleWeightPipeline([("model", Ridge(alpha=5.0))])
    blend = WeightedBlendRegressor(pipe_a, pipe_b, weight_a=0.6)
    blend.fit(X, y_reg, sample_weight=sw)
    preds = blend.predict(X)
    assert preds.shape == (40,)

    cal = CalibratedClassifierCV(
        SampleWeightPipeline([("model", LogisticRegression())]), method="sigmoid", cv=3
    )
    cal.fit(X, y_clf, sample_weight=sw)
    probs = cal.predict_proba(X)[:, 1]
    assert probs.shape == (40,)

    splits = [(np.arange(0, 30), np.arange(30, 40)), (np.arange(10, 40), np.arange(0, 10))]
    rk = optimize_ranking_weight(
        y_reg, preds, probs, splits, y_reg[:10], preds[:10], probs[:10]
    )
    assert 0.5 <= rk["ranking_weight_reg"] <= 0.9


def test_dismissal_learning_penalizes_similar_items(tmp_path: Path) -> None:
    cfg = _temp_cfg(tmp_path)
    # Seed a candidate parquet with a dismissed item and record dismissal
    pd.DataFrame(
        [
            {
                "tmdb_id": 777777,
                "media_type": "movie",
                "tmdb_title": "Generic Ghost Procedural",
                "release_year": 2020,
                "genres": ["Drama", "Mystery"],
                "directors": ["Dir X"],
                "keywords": ["ghost"],
                "tagline": "",
                "overview": "A detective talks to ghosts every week in a procedural mystery.",
            }
        ]
    ).to_parquet(cfg.data_dir / "tmdb_movie_candidates.parquet", index=False)

    record_feedback(777777, "movie", "dismiss", settings=cfg)
    dis_df = load_dismissed_records(cfg)
    assert len(dis_df) == 1

    # Encode dismissed item using real ST encoder, then score an identical vs orthogonal vector
    from src.features import _get_sentence_transformer, build_semantic_text

    st = _get_sentence_transformer(cfg.embedding_model)
    dis_vec = np.asarray(
        st.encode([build_semantic_text(dis_df.iloc[0])], normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )[0]
    orth_vec = np.roll(dis_vec, 10)
    orth_vec = orth_vec - np.dot(orth_vec, dis_vec) * dis_vec
    orth_vec = orth_vec / np.linalg.norm(orth_vec)

    cand_emb = np.vstack([dis_vec, orth_vec])
    penalties = _compute_dismissal_penalties(cand_emb, cfg)
    assert penalties[0] > 0.3
    assert penalties[1] == 0.0
