"""Tests for incremental user ratings, CSV merge, and FastAPI web endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.config import Settings, get_settings
from src.ingest import run_ingest
from src.user_data import add_user_rating
from src.web import create_app


def _make_temp_settings(tmp_path: Path) -> Settings:
    base = get_settings()
    cfg = Settings(
        letterboxd_dir=base.letterboxd_dir,
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        plots_dir=tmp_path / "outputs" / "plots",
        tmdb_api_key="",  # avoid live TMDB calls in unit tests
    )
    cfg.ensure_dirs()
    return cfg


def test_incremental_user_rating_merges_into_ingest(tmp_path: Path) -> None:
    cfg = _make_temp_settings(tmp_path)
    add_user_rating(
        name="Test Unseen Film",
        year=2025,
        rating=4.5,
        liked=True,
        tmdb_id=9999999,
        media_type="movie",
        settings=cfg,
    )
    ratings_df, watched_df, _ = run_ingest(cfg)
    assert len(ratings_df) == 1168
    assert len(watched_df) == 1379
    row = ratings_df[ratings_df["Letterboxd URI"] == "tmdb:movie:9999999"].iloc[0]
    assert row["Rating"] == 4.5
    assert bool(row["is_liked"]) is True
    assert int(row["is_elite"]) == 1


def test_web_app_endpoints_and_rate_api(tmp_path: Path) -> None:
    cfg = _make_temp_settings(tmp_path)
    app = create_app(cfg)
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Letterboxd Taste ML" in r_home.text

    r_ov = client.get("/api/overview")
    assert r_ov.status_code == 200
    assert "counts" in r_ov.json()

    r_rate = client.post(
        "/api/rate",
        json={
            "name": "Dune: Part Two",
            "year": 2024,
            "rating": 5.0,
            "liked": True,
            "tmdb_id": 693134,
            "media_type": "movie",
            "auto_retrain": False,
        },
    )
    assert r_rate.status_code == 200
    assert r_rate.json()["saved"]["Rating"] == 5.0
    assert (cfg.data_dir / "user_ratings.csv").exists()

    r_genres = client.get("/api/tmdb/genres")
    assert r_genres.status_code == 200
    assert "movie" in r_genres.json() and "tv" in r_genres.json()
    assert len(r_genres.json()["movie"]) >= 10
