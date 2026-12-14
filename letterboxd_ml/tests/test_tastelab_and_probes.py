"""Tests for editable aesthetic probes and pure data-driven TasteVectorTransformer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.config import Settings, get_settings
from src.features import (
    AESTHETIC_PROBES,
    PROBE_COLS,
    TasteVectorTransformer,
    build_feature_matrix_df,
    get_transformed_feature_names,
    load_aesthetic_probes,
    make_preprocessor,
    reset_aesthetic_probes,
    save_aesthetic_probes,
)
from src.web import create_app


def _make_temp_settings(tmp_path: Path) -> Settings:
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


def test_taste_vector_transformer_continuous_and_binary() -> None:
    rng = np.random.default_rng(123)
    n = 36
    df = pd.DataFrame(
        {
            "release_year": [2020.0] * n,
            "runtime_min": [110.0] * n,
            "vote_average": [7.5] * n,
            "vote_count": [1500] * n,
            "popularity": [20.0] * n,
            "media_type": ["movie"] * n,
            "genres": [["Drama"] for _ in range(n)],
            "keywords": [[f"k_{i % 3}"] for i in range(n)],
            "directors": [[f"d_{i % 4}"] for i in range(n)],
            "cinematographers": [[f"dop_{i % 3}"] for i in range(n)],
            "composers": [[f"comp_{i % 3}"] for i in range(n)],
            "writers": [[f"w_{i % 3}"] for i in range(n)],
            "production_companies": [[f"s_{i % 2}"] for i in range(n)],
            "production_countries": [["US"] for _ in range(n)],
            "original_language": ["en"] * n,
            "overview": ["A mystery story."] * n,
        }
    )
    emb = rng.normal(size=(n, 384)).astype(np.float32)
    rec_emb = rng.normal(size=(n, 384)).astype(np.float32)
    probes = rng.uniform(0.0, 0.5, size=(n, len(PROBE_COLS))).astype(np.float32)
    X = build_feature_matrix_df(df, emb, reception_embeddings=rec_emb, probe_scores=probes)

    y_reg = np.array([5.0 if i % 3 == 0 else (2.0 if i % 3 == 1 else 3.5) for i in range(n)])
    pre_dd = make_preprocessor(
        emb_dim=384,
        pca_dim=8,
        rec_pca_dim=6,
        random_seed=42,
        include_probes=False,
        include_taste_vectors=True,
        n_taste_clusters=4,
    )
    Xt_train = pre_dd.fit_transform(X.iloc[:24], y_reg[:24])
    Xt_test = pre_dd.transform(X.iloc[24:])
    names = get_transformed_feature_names(pre_dd)

    assert len(names) == Xt_train.shape[1]
    assert "vibe_cinematography" not in names
    assert "taste_plot_polarity" in names
    assert "taste_rec_polarity" in names
    assert "taste_cluster_0" in names
    assert "taste_cluster_3" in names
    assert not np.isnan(Xt_train).any()
    assert not np.isnan(Xt_test).any()

    # Also verify TasteVectorTransformer works cleanly on binary classification labels (0/1)
    y_clf = np.array([1 if v >= 4.5 else 0 for v in y_reg])
    tv = TasteVectorTransformer(emb_dim=384, n_clusters=4, random_seed=42)
    emb_cols = [f"emb_{i}" for i in range(384)] + [f"rec_emb_{i}" for i in range(384)]
    tv_out = tv.fit_transform(X[emb_cols].iloc[:24], y_clf[:24])
    assert tv_out.shape == (24, 6)
    assert not np.isnan(tv_out).any()


def test_custom_probes_save_load_reset(tmp_path: Path) -> None:
    cfg = _make_temp_settings(tmp_path)
    initial = load_aesthetic_probes(cfg)
    assert len(initial) == len(AESTHETIC_PROBES)
    assert all(not p["is_custom"] for p in initial)

    edited = [{"key": p["key"], "label": p["label"], "prompt": p["prompt"]} for p in initial]
    edited[0]["label"] = "Witty Dialogue"
    edited[0]["prompt"] = "razor-sharp dialogue, clever banter, screwball comedy"
    saved = save_aesthetic_probes(edited, settings=cfg)
    assert saved[0]["label"] == "Witty Dialogue"
    assert saved[0]["is_custom"] is True
    assert saved[1]["is_custom"] is False

    reloaded = load_aesthetic_probes(cfg)
    assert reloaded[0]["prompt"] == "razor-sharp dialogue, clever banter, screwball comedy"

    restored = reset_aesthetic_probes(cfg)
    assert restored[0]["prompt"] == AESTHETIC_PROBES[PROBE_COLS[0]]
    assert all(not p["is_custom"] for p in restored)


def test_web_probes_and_datadriven_endpoints(tmp_path: Path) -> None:
    cfg = _make_temp_settings(tmp_path)
    app = create_app(cfg)
    client = TestClient(app)

    r_get = client.get("/api/probes")
    assert r_get.status_code == 200
    probes = r_get.json()["probes"]
    assert len(probes) == 8

    probes[2]["label"] = "Nonlinear Structure"
    probes[2]["prompt"] = "puzzle-box narrative, nonlinear timeline, unreliable narrator"
    r_put = client.put("/api/probes", json={"probes": probes, "retrain": False})
    assert r_put.status_code == 200
    assert r_put.json()["probes"][2]["label"] == "Nonlinear Structure"
    assert r_put.json()["probes"][2]["is_custom"] is True

    r_dd = client.get("/api/datadriven/info")
    assert r_dd.status_code == 200
    assert r_dd.json()["ready"] is False

    r_ov_dd = client.get("/api/overview?model_mode=datadriven")
    assert r_ov_dd.status_code == 200
    assert r_ov_dd.json()["model_mode"] == "datadriven"
    assert r_ov_dd.json()["datadriven_ready"] is False

    r_reset = client.post("/api/probes/reset")
    assert r_reset.status_code == 200
    assert r_reset.json()["probes"][2]["is_custom"] is False
