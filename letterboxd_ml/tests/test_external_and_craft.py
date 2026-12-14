"""Tests for external enrichment parsers, multi-platform consensus, and craft features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.enrich_external import (
    attach_external_features_to_df,
    extract_reception_section,
    extract_scores_from_text,
    parse_omdb_awards,
)
from src.features import build_feature_matrix_df, get_transformed_feature_names, make_preprocessor


def test_parse_omdb_awards() -> None:
    assert parse_omdb_awards("Won 2 Oscars. 50 wins & 80 nominations total") == (2, 0, 50, 80)
    assert parse_omdb_awards("Nominated for 3 Oscars. 15 wins & 62 nominations total") == (
        0,
        3,
        15,
        62,
    )
    assert parse_omdb_awards("N/A") == (0, 0, 0, 0)
    assert parse_omdb_awards("") == (0, 0, 0, 0)


def test_extract_reception_section_and_scores() -> None:
    wiki_text = (
        "== Plot ==\nSomething happens.\n\n"
        "== Reception ==\n\n"
        "=== Box office ===\nThe film grossed $100 million worldwide.\n\n"
        "=== Critical response ===\n"
        "On the review aggregator website Rotten Tomatoes, 93% of 250 critics' reviews are positive. "
        "Metacritic, which uses a weighted average, assigned the film a score of 87 out of 100. "
        "Critics praised the haunting cinematography, gloomy atmosphere, and unsettling musical score.\n\n"
        "== Legacy ==\nWidely acclaimed.\n"
    )
    sec = extract_reception_section(wiki_text)
    assert "Box office" not in sec
    assert "grossed $100 million" not in sec
    assert "haunting cinematography" in sec

    rt, mc = extract_scores_from_text(sec)
    assert rt == 93.0
    assert mc == 87.0


def test_attach_external_features_and_fallback() -> None:
    df = pd.DataFrame(
        {
            "tmdb_id": [1, 2],
            "imdb_id": ["tt0000001", "tt0000002"],
            "tmdb_title": ["Film A", "Film B"],
        }
    )
    imdb_df = pd.DataFrame(
        {
            "imdb_id": ["tt0000001"],
            "imdb_rating": [8.2],
            "imdb_votes": [250000],
        }
    )
    omdb_cache = {
        "tt0000001": {
            "imdb_id": "tt0000001",
            "status": "ok",
            "rt_tomatometer": 91.0,
            "metacritic_score": 84.0,
            "awards_text": "Won 1 Oscar. 10 wins & 20 nominations total",
            "oscar_wins": 1,
            "oscar_noms": 0,
            "award_wins": 10,
            "award_noms": 20,
        }
    }
    wiki_cache = {
        "tt0000002": {
            "imdb_id": "tt0000002",
            "status": "ok",
            "reception_text": "Praised for gloomy cinematography.",
            "wiki_rt_score": 88.0,
            "wiki_mc_score": 79.0,
        }
    }
    out = attach_external_features_to_df(df, imdb_df, omdb_cache, wiki_cache)
    assert out.loc[0, "imdb_rating"] == 8.2
    assert out.loc[0, "rt_tomatometer"] == 91.0
    assert out.loc[0, "oscar_wins"] == 1
    assert np.isnan(out.loc[1, "imdb_rating"])
    assert out.loc[1, "rt_tomatometer"] == 88.0
    assert out.loc[1, "metacritic_score"] == 79.0
    assert "gloomy cinematography" in out.loc[1, "reception_text"]


def test_dual_embeddings_craft_and_probes_pipeline_no_nans() -> None:
    rng = np.random.default_rng(7)
    n = 32
    df = pd.DataFrame(
        {
            "release_year": [2019.0] * n,
            "runtime_min": [115.0 if i % 3 != 0 else np.nan for i in range(n)],
            "vote_average": [7.4] * n,
            "vote_count": [1200] * n,
            "popularity": [30.0] * n,
            "imdb_rating": [7.8 if i % 4 != 0 else np.nan for i in range(n)],
            "imdb_votes": [50000] * n,
            "rt_tomatometer": [89.0 if i % 2 == 0 else np.nan for i in range(n)],
            "metacritic_score": [82.0 if i % 3 == 0 else np.nan for i in range(n)],
            "oscar_wins": [1 if i % 5 == 0 else 0 for i in range(n)],
            "oscar_noms": [2 if i % 5 == 0 else 0 for i in range(n)],
            "award_wins": [10] * n,
            "award_noms": [20] * n,
            "media_type": ["movie"] * n,
            "genres": [["Drama", "Thriller"] for _ in range(n)],
            "keywords": [[f"kw_{i % 4}"] for i in range(n)],
            "directors": [[f"dir_{i % 5}"] for i in range(n)],
            "cinematographers": [[f"dop_{i % 3}"] for i in range(n)],
            "composers": [[f"comp_{i % 3}"] for i in range(n)],
            "writers": [[f"writ_{i % 4}"] for i in range(n)],
            "production_companies": [[f"studio_{i % 3}"] for i in range(n)],
            "production_countries": [["US"] for _ in range(n)],
            "original_language": ["en"] * n,
            "overview": ["A gloomy psychological mystery."] * n,
            "reception_text": ["Critics praised the cinematography and score."] * n,
        }
    )
    emb = rng.normal(size=(n, 384)).astype(np.float32)
    rec_emb = rng.normal(size=(n, 384)).astype(np.float32)
    probes = rng.uniform(0.1, 0.7, size=(n, 8)).astype(np.float32)

    X = build_feature_matrix_df(df, emb, reception_embeddings=rec_emb, probe_scores=probes)
    assert "runtime_missing" not in X.columns
    assert "consensus_mean" in X.columns
    assert "critic_vs_crowd_gap" in X.columns
    assert "vibe_cinematography" in X.columns

    y = rng.uniform(2.0, 5.0, size=n)
    pre = make_preprocessor(
        emb_dim=384, pca_dim=8, rec_pca_dim=6, random_seed=42, include_probes=True
    )
    Xt_train = pre.fit_transform(X.iloc[:22], y[:22])
    Xt_test = pre.transform(X.iloc[22:])

    names = get_transformed_feature_names(pre)
    assert len(names) == Xt_train.shape[1]
    assert "te_dop" in names
    assert "te_comp" in names
    assert "vibe_gloomy_bleak" in names
    assert not np.isnan(Xt_train).any()
    assert not np.isnan(Xt_test).any()
