"""Tests verifying zero overlap between recommendations and watched/rated titles."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.config import get_settings
from src.features import build_feature_matrix_df, make_preprocessor
from src.recommend import _explain_rows, build_exclusion_sets, is_excluded_title


def test_exclusion_filter_catches_anthology_and_exact_titles() -> None:
    ratings_df = pd.DataFrame({"Name": ["Black Mirror: White Christmas", "Chernobyl"]})
    watched_df = pd.DataFrame({"Name": ["Love, Death & Robots: The Witness", "The Penguin"]})
    watchlist_df = pd.DataFrame({"Name": ["Severance"]})

    ex_ids, ex_titles = build_exclusion_sets(ratings_df, watched_df, watchlist_df)

    assert is_excluded_title("Black Mirror", 999999, ex_ids, ex_titles)
    assert is_excluded_title("Love, Death & Robots", 999998, ex_ids, ex_titles)
    assert is_excluded_title("Chernobyl", 87108, ex_ids, ex_titles)
    assert is_excluded_title("The Penguin", 194764, ex_ids, ex_titles)
    assert is_excluded_title("Severance", 95396, ex_ids, ex_titles)
    assert not is_excluded_title("Dark", 70523, ex_ids, ex_titles)


def test_year_guarded_exclusion_allows_remakes() -> None:
    ratings_df = pd.DataFrame({"Name": ["Dune", "Black Mirror: White Christmas"], "Year": [2021, 2014]})
    watched_df = pd.DataFrame({"Name": [], "Year": []})
    watchlist_df = pd.DataFrame({"Name": [], "Year": []})

    ex_ids, ex_titles = build_exclusion_sets(ratings_df, watched_df, watchlist_df)

    # Same release (or ±1 year) is excluded; 1984 remake is NOT excluded
    assert is_excluded_title("Dune", 438631, ex_ids, ex_titles, candidate_year=2021)
    assert not is_excluded_title("Dune", 841, ex_ids, ex_titles, candidate_year=1984)
    # Anthology prefix matches any year
    assert is_excluded_title("Black Mirror", 42009, ex_ids, ex_titles, candidate_year=2011)


def test_explanations_do_not_default_to_unseen_creator_affinity() -> None:
    rng = np.random.default_rng(7)
    n = 30
    df = pd.DataFrame(
        {
            "release_year": [2020.0] * n,
            "runtime_min": [110.0] * n,
            "vote_average": np.linspace(5.5, 8.5, n),
            "vote_count": [1000] * n,
            "popularity": [20.0] * n,
            "media_type": ["movie"] * n,
            "genres": [["Drama"] if i % 2 == 0 else ["Comedy"] for i in range(n)],
            "keywords": [[f"k_{i}"] for i in range(n)],
            "directors": [[f"dir_{i}"] for i in range(n)],
            "cinematographers": [[f"dop_{i}"] for i in range(n)],
            "composers": [[f"comp_{i}"] for i in range(n)],
            "writers": [[f"writ_{i}"] for i in range(n)],
            "production_companies": [[f"studio_{i}"] for i in range(n)],
            "production_countries": [["US"] for _ in range(n)],
            "original_language": ["en"] * n,
            "overview": ["Story"] * n,
        }
    )
    emb = rng.normal(size=(n, 384)).astype(np.float32)
    X = build_feature_matrix_df(df, emb)
    y = np.linspace(2.5, 4.8, n)
    pipe = Pipeline([("prep", make_preprocessor(emb_dim=384, random_seed=42)), ("model", Ridge(alpha=10.0))])
    pipe.fit(X, y)

    # Candidate with unseen creators & high TMDB vote_average should NOT claim Writer/DoP/Director Affinity
    cand = df.iloc[[0]].copy()
    cand["vote_average"] = 8.9
    cand["directors"] = [["Totally Unseen Director"]]
    cand["writers"] = [["Totally Unseen Writer"]]
    cand["cinematographers"] = [["Totally Unseen DoP"]]
    X_cand = build_feature_matrix_df(cand, emb[[0]])
    drivers = _explain_rows(pipe, X_cand, top_n=3)
    assert "Writer Affinity" not in drivers[0]
    assert "Director Affinity" not in drivers[0]


def test_series_recommendations_have_zero_overlap_if_present() -> None:
    cfg = get_settings()
    rec_path = cfg.outputs_dir / "series_recommendations.csv"
    if not rec_path.exists():
        return

    rec_df = pd.read_csv(rec_path)
    ratings_df = pd.read_parquet(cfg.data_dir / "letterboxd_master.parquet")
    watched_df = pd.read_parquet(cfg.data_dir / "letterboxd_watched.parquet")
    watchlist_df = pd.read_parquet(cfg.data_dir / "letterboxd_watchlist.parquet")
    enriched_r = pd.read_parquet(cfg.data_dir / "tmdb_enriched.parquet")
    enriched_w = pd.read_parquet(cfg.data_dir / "tmdb_watchlist.parquet")

    ex_ids, ex_titles = build_exclusion_sets(
        ratings_df, watched_df, watchlist_df, enriched_r, enriched_w
    )
    for _, row in rec_df.iterrows():
        cand_yr = int(row["release_year"]) if pd.notna(row.get("release_year")) else None
        assert not is_excluded_title(
            str(row["tmdb_title"]),
            int(row["tmdb_id"]),
            ex_ids,
            ex_titles,
            candidate_year=cand_yr,
        ), f"Leakage in series recommendations: {row['tmdb_title']}"
