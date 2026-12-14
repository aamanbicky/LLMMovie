"""Tests for Letterboxd CSV ingestion and normalization."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import Settings, get_settings
from src.ingest import normalize_title, run_ingest


def test_normalize_title_unicode_and_dashes() -> None:
    assert normalize_title("Bāhubali: The Beginning") == "bahubali the beginning"
    assert normalize_title("Léon: The Professional") == "leon the professional"
    assert normalize_title("Spider-Man: Across the Spider–Verse") == "spider man across the spider verse"
    assert normalize_title("  Test — Title  ") == "test title"


def test_ingest_verified_counts_and_derived_columns(tmp_path: Path) -> None:
    base = get_settings()
    cfg = Settings(
        letterboxd_dir=base.letterboxd_dir,
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        plots_dir=tmp_path / "outputs" / "plots",
        tmdb_api_key="",
    )
    ratings_df, watched_df, watchlist_df = run_ingest(cfg)

    assert len(ratings_df) == 1167
    assert len(watched_df) == 1378
    assert len(watchlist_df) == 123

    likes_df = pd.read_csv(cfg.letterboxd_dir / "likes" / "films.csv", encoding="utf-8-sig")
    assert len(likes_df) == 17

    assert int(ratings_df["is_live_2026"].sum()) == 100
    assert int((~ratings_df["is_live_2026"]).sum()) == 1067

    # is_elite must cover all >= 4.5 ratings plus any liked films
    assert (ratings_df.loc[ratings_df["Rating"] >= 4.5, "is_elite"] == 1).all()
    assert (ratings_df.loc[ratings_df["is_liked"], "is_elite"] == 1).all()
    assert ratings_df["rating_bin"].isin(["<=2.5", "3.0", "3.5", "4.0", ">=4.5"]).all()
    assert (cfg.data_dir / "letterboxd_master.parquet").exists()
