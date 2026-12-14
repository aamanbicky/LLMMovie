"""Tests for Hidden Gems, feedback (dismiss/undo), watchlist add/remove, and backtest guard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.config import Settings, get_settings
from src.feedback import hidden_ids, record_feedback
from src.ingest import run_ingest
from src.train import evaluate_obscure_backtest
from src.user_data import add_to_watchlist, add_user_rating, remove_from_watchlist
from src.web import create_app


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


def test_feedback_dismiss_and_undo(tmp_path: Path) -> None:
    cfg = _temp_cfg(tmp_path)
    # Seed a small gems CSV
    pd.DataFrame(
        [
            {
                "tmdb_title": "Obscure Gem A",
                "release_year": 2021,
                "tmdb_id": 111111,
                "pred_rating": 4.1,
                "p_elite": 0.35,
                "composite_score": 1.2,
                "gem_score": 1.2,
                "vote_average": 7.4,
                "vote_count": 350,
                "genres": "['Drama']",
                "directors": "['Dir A']",
                "original_language": "en",
                "because_you_loved": "Prisoners (4.5★)",
                "top_drivers": "+Director Affinity",
            }
        ]
    ).to_csv(cfg.outputs_dir / "movie_hidden_gems.csv", index=False)

    client = TestClient(create_app(cfg))
    assert len(client.get("/api/movies?mode=gems").json()) == 1

    r = client.post("/api/feedback", json={"tmdb_id": 111111, "media_type": "movie", "action": "dismiss"})
    assert r.status_code == 200
    assert ("movie", 111111) in hidden_ids(cfg)
    assert len(client.get("/api/movies?mode=gems").json()) == 0

    record_feedback(111111, "movie", "undo_dismiss", settings=cfg)
    assert len(client.get("/api/movies?mode=gems").json()) == 1


def test_watchlist_add_survives_ingest_and_rate_removes(tmp_path: Path) -> None:
    cfg = _temp_cfg(tmp_path)
    pd.DataFrame(
        [
            {
                "tmdb_title": "Hidden Film B",
                "release_year": 2019,
                "tmdb_id": 222222,
                "pred_rating": 4.0,
                "p_elite": 0.30,
                "composite_score": 1.1,
                "gem_score": 1.1,
                "vote_average": 7.2,
                "vote_count": 420,
                "genres": "['Thriller']",
                "directors": "['Dir B']",
                "original_language": "ko",
                "because_you_loved": "Memories of Murder (5.0★)",
                "top_drivers": "+Thriller",
            }
        ]
    ).to_csv(cfg.outputs_dir / "movie_hidden_gems.csv", index=False)

    client = TestClient(create_app(cfg))
    res = client.post(
        "/api/watchlist",
        json={
            "tmdb_id": 222222,
            "media_type": "movie",
            "name": "Hidden Film B",
            "year": 2019,
            "pred_rating": 4.0,
            "p_elite": 0.30,
        },
    )
    assert res.status_code == 200
    assert len(client.get("/api/movies?mode=gems").json()) == 0
    wl = client.get("/api/watchlist").json()
    assert any(r["tmdb_id"] == 222222 and r["source"] == "app" for r in wl)

    # Re-ingest Letterboxd export: app watchlist item must survive
    _, _, wl_df = run_ingest(cfg)
    assert "tmdb:movie:222222" in set(wl_df["Letterboxd URI"])

    # Rating it removes it from app watchlist
    add_user_rating("Hidden Film B", 2019, 4.5, liked=True, tmdb_id=222222, media_type="movie", settings=cfg)
    wl_after = client.get("/api/watchlist").json()
    assert not any(r.get("tmdb_id") == 222222 for r in wl_after)

    # Undo/remove helper works
    add_to_watchlist("Temp", 2020, 333333, "movie", settings=cfg)
    assert remove_from_watchlist("movie", 333333, settings=cfg) is True


def test_obscure_backtest_guard_disables_harmful_damping() -> None:
    rng = np.random.default_rng(7)
    n = 100
    votes = np.linspace(50, 1400, n)
    # True rating is strongly positively correlated with votes, and oof matches true
    y_true = np.linspace(2.5, 4.8, n) + rng.normal(0, 0.05, n)
    oof = y_true.copy()
    bt = evaluate_obscure_backtest(votes, y_true, oof)
    assert bt["fame_damping_enabled"] is False


def test_gems_outputs_if_present() -> None:
    cfg = get_settings()
    for fname in ("movie_hidden_gems.csv", "series_hidden_gems.csv"):
        p = cfg.outputs_dir / fname
        if not p.exists():
            continue
        df = pd.read_csv(p)
        assert (df["vote_count"] <= 2000).all()
        assert "because_you_loved" in df.columns
