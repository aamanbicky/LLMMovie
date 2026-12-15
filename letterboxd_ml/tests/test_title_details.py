"""Tests for rich title details, inline trailers, external link redirects, rated library, and mood ranking."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline

from src.config import Settings
from src.features import build_feature_matrix_df, make_preprocessor
from src.title_details import _rank_videos, enrich_table_rows, resolve_external_link
from src.web import create_app


def _write_fixture_workspace(tmp_path: Path, with_models: bool = True) -> Settings:
    lb_dir = tmp_path / "letterboxd_export"
    lb_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "Date": "2025-05-01",
                "Name": "No Country for Old Men",
                "Year": 2007,
                "Letterboxd URI": "https://boxd.it/eByzjb",
                "Rating": 5.0,
                "Rewatch": "",
                "Review": "<b>Evil is random</b> and relentless.",
                "Tags": "",
                "Watched Date": "2025-05-01",
            }
        ]
    ).to_csv(lb_dir / "reviews.csv", index=False)

    cfg = Settings(
        letterboxd_dir=lb_dir,
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        plots_dir=tmp_path / "outputs" / "plots",
        tmdb_api_key="",
    )
    cfg.ensure_dirs()

    # Deterministic 384-D embeddings: film 101 aligns closely with 102 (loved) & candidate 201, orthogonal to 103 (low)
    e1 = np.zeros(384, dtype=np.float32)
    e1[0] = 0.9
    e1[1] = 0.43589
    e2 = np.zeros(384, dtype=np.float32)
    e2[0] = 0.92
    e2[1] = 0.39192
    e3 = np.zeros(384, dtype=np.float32)
    e3[0] = 0.6
    e3[2] = 0.8

    rated_rows = [
        {
            "Name": "No Country for Old Men",
            "Year": 2007,
            "Letterboxd URI": "https://boxd.it/eByzjb",
            "Rating": 5.0,
            "Date": "2025-05-01",
            "is_liked": True,
            "is_elite": 1,
            "tmdb_id": 101,
            "imdb_id": "tt0477348",
            "media_type": "movie",
            "tmdb_title": "No Country for Old Men",
            "original_title": "No Country for Old Men",
            "release_year": 2007,
            "runtime_min": 122.0,
            "genres": ["Crime", "Drama", "Thriller"],
            "keywords": ["texas", "hitman", "money"],
            "overview": "Violence and mayhem ensue after a hunter stumbles upon cash.",
            "tagline": "There are no clean getaways.",
            "directors": ["Joel Coen", "Ethan Coen"],
            "writers": ["Joel Coen"],
            "cinematographers": ["Roger Deakins"],
            "composers": ["Carter Burwell"],
            "editors": ["Roderick Jaynes"],
            "top_cast": ["Javier Bardem", "Josh Brolin"],
            "production_companies": ["Miramax"],
            "production_countries": ["US"],
            "original_language": "en",
            "vote_average": 8.0,
            "vote_count": 11500,
            "popularity": 45.0,
            "imdb_rating": 8.2,
            "imdb_votes": 1050000,
            "rt_tomatometer": 93.0,
            "metacritic_score": 92.0,
            "awards_text": "Won 4 Oscars",
            "oscar_wins": 4,
            "oscar_noms": 8,
            "award_wins": 164,
            "award_noms": 140,
            "reception_text": "Critics hailed it as a bleak masterpiece.",
            "tmdb_reviews": "Unforgettable tension.",
        },
        {
            "Name": "Fargo",
            "Year": 1996,
            "Letterboxd URI": "https://boxd.it/29FU",
            "Rating": 4.5,
            "Date": "2024-03-10",
            "is_liked": True,
            "is_elite": 1,
            "tmdb_id": 102,
            "imdb_id": "tt0116282",
            "media_type": "movie",
            "tmdb_title": "Fargo",
            "original_title": "Fargo",
            "release_year": 1996,
            "runtime_min": 98.0,
            "genres": ["Crime", "Drama", "Thriller"],
            "keywords": ["snow", "kidnapping"],
            "overview": "A car salesman stages his wife's kidnapping.",
            "tagline": "A homespun murder story.",
            "directors": ["Joel Coen"],
            "writers": ["Joel Coen"],
            "cinematographers": ["Roger Deakins"],
            "composers": ["Carter Burwell"],
            "editors": ["Roderick Jaynes"],
            "top_cast": ["Frances McDormand"],
            "production_companies": ["PolyGram"],
            "production_countries": ["US"],
            "original_language": "en",
            "vote_average": 7.9,
            "vote_count": 7800,
            "popularity": 30.0,
            "imdb_rating": 8.1,
            "imdb_votes": 730000,
            "rt_tomatometer": 95.0,
            "metacritic_score": 88.0,
            "awards_text": "Won 2 Oscars",
            "oscar_wins": 2,
            "oscar_noms": 7,
            "award_wins": 84,
            "award_noms": 59,
            "reception_text": "Darkly funny crime classic.",
            "tmdb_reviews": "Brilliant Coen craft.",
        },
        {
            "Name": "Generic B-Action",
            "Year": 2019,
            "Letterboxd URI": "https://boxd.it/low1",
            "Rating": 2.0,
            "Date": "2024-01-05",
            "is_liked": False,
            "is_elite": 0,
            "tmdb_id": 103,
            "imdb_id": "tt9999103",
            "media_type": "movie",
            "tmdb_title": "Generic B-Action",
            "original_title": "Generic B-Action",
            "release_year": 2019,
            "runtime_min": 95.0,
            "genres": ["Action", "Thriller"],
            "keywords": ["chase"],
            "overview": "A formulaic chase film.",
            "tagline": "",
            "directors": ["John Doe"],
            "writers": ["John Doe"],
            "cinematographers": ["Jane Doe"],
            "composers": ["Anon"],
            "editors": ["Anon"],
            "top_cast": ["Actor One"],
            "production_companies": ["Studio X"],
            "production_countries": ["US"],
            "original_language": "en",
            "vote_average": 5.5,
            "vote_count": 400,
            "popularity": 8.0,
            "imdb_rating": 5.4,
            "imdb_votes": 5000,
            "rt_tomatometer": 32.0,
            "metacritic_score": 38.0,
            "awards_text": "",
            "oscar_wins": 0,
            "oscar_noms": 0,
            "award_wins": 0,
            "award_noms": 0,
            "reception_text": "",
            "tmdb_reviews": "",
        },
    ]
    # Duplicate rated rows slightly so CV / fitting has enough samples if models are trained
    rated_df = pd.DataFrame(rated_rows)
    rated_df.to_parquet(cfg.data_dir / "tmdb_enriched.parquet", index=False)
    np.save(cfg.data_dir / "embeddings_ratings.npy", np.vstack([e1, e2, e3]))
    (cfg.data_dir / "embeddings_ratings.ids.json").write_text(json.dumps(["101", "102", "103"]), encoding="utf-8")

    # Watchlist & Candidates
    pd.DataFrame(columns=["tmdb_id", "media_type", "Name", "Year"]).to_parquet(
        cfg.data_dir / "tmdb_watchlist.parquet", index=False
    )

    cand_rows = [
        {
            "tmdb_id": 201,
            "imdb_id": "tt0443706",
            "media_type": "movie",
            "tmdb_title": "Zodiac",
            "release_year": 2007,
            "runtime_min": 157.0,
            "genres": ["Crime", "Mystery", "Thriller"],
            "directors": ["David Fincher"],
            "original_language": "en",
            "vote_average": 7.5,
            "vote_count": 10000,
            "imdb_rating": 7.7,
            "rt_tomatometer": 90.0,
            "metacritic_score": 79.0,
            "overview": "Obsessive investigation into the Zodiac killer.",
        },
        {
            "tmdb_id": 202,
            "imdb_id": "tt1234202",
            "media_type": "movie",
            "tmdb_title": "Small Town Noir Gem",
            "release_year": 2018,
            "runtime_min": 99.0,
            "genres": ["Crime", "Thriller"],
            "directors": ["Indie Dir"],
            "original_language": "en",
            "vote_average": 7.3,
            "vote_count": 900,
            "imdb_rating": 7.4,
            "rt_tomatometer": 88.0,
            "metacritic_score": 75.0,
            "overview": "A quiet small town mystery.",
        },
    ]
    pd.DataFrame([cand_rows[0]]).to_parquet(cfg.data_dir / "tmdb_movie_candidates.parquet", index=False)
    np.save(cfg.data_dir / "embeddings_movies.npy", np.vstack([e2]))
    (cfg.data_dir / "embeddings_movies.ids.json").write_text(json.dumps(["201"]), encoding="utf-8")

    pd.DataFrame([cand_rows[1]]).to_parquet(cfg.data_dir / "tmdb_movie_gems.parquet", index=False)
    np.save(cfg.data_dir / "embeddings_movie_gems.npy", np.vstack([e2]))
    (cfg.data_dir / "embeddings_movie_gems.ids.json").write_text(json.dumps(["202"]), encoding="utf-8")

    pd.DataFrame(
        [
            {
                "tmdb_title": "Zodiac",
                "release_year": 2007,
                "tmdb_id": 201,
                "pred_rating": 4.42,
                "p_elite": 0.62,
                "composite_score": 1.85,
                "vote_average": 7.5,
                "vote_count": 10000,
                "imdb_rating": 7.7,
                "rt_tomatometer": 90.0,
                "metacritic_score": 79.0,
                "awards_text": "",
                "genres": ["Crime", "Mystery", "Thriller"],
                "directors": ["David Fincher"],
                "original_language": "en",
                "top_drivers": "+Crime, +Thriller",
            }
        ]
    ).to_csv(cfg.outputs_dir / "movie_recommendations.csv", index=False)

    # Cached TMDB extended detail (videos + watch providers + cast + recs)
    det_rec = {
        "tmdb_id": 101,
        "media_type": "movie",
        "imdb_id": "tt0477348",
        "tmdb_title": "No Country for Old Men",
        "original_title": "No Country for Old Men",
        "release_date": "2007-11-09",
        "release_year": 2007,
        "runtime_min": 122.0,
        "genres": ["Crime", "Drama", "Thriller"],
        "keywords": ["texas", "hitman"],
        "overview": "Violence and mayhem ensue.",
        "tagline": "There are no clean getaways.",
        "directors": ["Joel Coen", "Ethan Coen"],
        "writers": ["Joel Coen"],
        "cinematographers": ["Roger Deakins"],
        "composers": ["Carter Burwell"],
        "editors": ["Roderick Jaynes"],
        "top_cast": ["Javier Bardem"],
        "cast_detailed": [{"name": "Javier Bardem", "character": "Anton Chigurh", "profile_url": ""}],
        "original_language": "en",
        "production_countries": ["US"],
        "production_companies": ["Miramax"],
        "vote_average": 8.0,
        "vote_count": 11500,
        "poster_path": "/poster101.jpg",
        "backdrop_path": "/back101.jpg",
        "tmdb_reviews_list": [
            {"author": "CriticA", "rating": 10.0, "created_at": "2024-01-01", "content": "Masterpiece.", "url": ""}
        ],
        "videos": _rank_videos(
            [
                {"site": "YouTube", "key": "teaser1", "name": "Teaser", "type": "Teaser", "official": False, "iso_639_1": "en"},
                {"site": "YouTube", "key": "trailer1", "name": "Official Trailer", "type": "Trailer", "official": True, "iso_639_1": "en"},
            ]
        ),
        "watch_providers": {
            "countries": {
                "US": {"link": "https://www.themoviedb.org/movie/101/watch", "flatrate": [{"name": "Paramount+", "logo_url": ""}], "free": [], "rent": [{"name": "Apple TV", "logo_url": ""}], "buy": []},
                "MY": {"link": "https://www.themoviedb.org/movie/101/watch", "flatrate": [{"name": "Netflix", "logo_url": ""}], "free": [], "rent": [], "buy": []},
            },
            "available_countries": ["MY", "US"],
        },
        "tmdb_recommendations": [
            {"tmdb_id": 201, "media_type": "movie", "title": "Zodiac", "year": 2007, "vote_average": 7.5, "vote_count": 10000, "poster_url": "", "overview": "Investigation."}
        ],
        "fetched_at": "2026-12-14T00:00:00+00:00",
    }
    (cfg.data_dir / "tmdb_detail_cache.jsonl").write_text(json.dumps(det_rec) + "\n", encoding="utf-8")

    # Cached Wikidata external slugs
    (cfg.data_dir / "external_links_cache.jsonl").write_text(
        json.dumps(
            {
                "imdb_id": "tt0477348",
                "rt_id": "m/no_country_for_old_men",
                "mc_id": "movie/no-country-for-old-men",
                "lb_id": "no-country-for-old-men",
                "wiki_title": "No Country for Old Men",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    if with_models:
        # Train tiny lightweight Ridge & Logistic pipelines without CV requirements so live ML scoring runs offline
        train_df = pd.concat([rated_df] * 4, ignore_index=True)
        train_emb = np.vstack([e1, e2, e3] * 4)
        X_train = build_feature_matrix_df(train_df, train_emb, settings=cfg, include_cf=False)
        pre_reg = make_preprocessor(emb_dim=384, pca_dim=0, include_cf=False, include_taste_knn=False)
        reg_pipe = Pipeline([("prep", pre_reg), ("model", Ridge(alpha=10.0))])
        # Override cv=0 on target encoders to avoid small-sample fold warnings
        for name, trans, _ in pre_reg.transformers:
            if name.startswith("te_"):
                trans.named_steps["enc"].cv = 0
        reg_pipe.fit(X_train, train_df["Rating"].to_numpy())

        pre_clf = make_preprocessor(emb_dim=384, pca_dim=0, include_cf=False, include_taste_knn=False)
        for name, trans, _ in pre_clf.transformers:
            if name.startswith("te_"):
                trans.named_steps["enc"].cv = 0
        clf_pipe = Pipeline([("prep", pre_clf), ("model", LogisticRegression(max_iter=200))])
        clf_pipe.fit(X_train, train_df["is_elite"].to_numpy())

        joblib.dump(reg_pipe, cfg.models_dir / "reg_best.joblib")
        joblib.dump(clf_pipe, cfg.models_dir / "clf_elite_best.joblib")

    return cfg


def test_title_detail_and_trailer_and_links(tmp_path: Path) -> None:
    cfg = _write_fixture_workspace(tmp_path, with_models=True)
    app = create_app(cfg)
    client = TestClient(app)

    # 1. Detail modal endpoint
    r = client.get("/api/title/movie/101")
    assert r.status_code == 200
    d = r.json()
    assert d["title"] == "No Country for Old Men"
    assert d["ratings"]["imdb_rating"] == 8.2
    assert d["ratings"]["rt_tomatometer"] == 93.0
    assert d["ratings"]["metacritic_score"] == 92.0
    assert d["links"]["imdb"] == "https://www.imdb.com/title/tt0477348/"
    assert d["links"]["rt"] == "https://www.rottentomatoes.com/m/no_country_for_old_men"
    assert d["links"]["metacritic"] == "https://www.metacritic.com/movie/no-country-for-old-men"
    assert d["links"]["letterboxd"] == "https://boxd.it/eByzjb"
    assert d["links"]["tmdb"] == "https://www.themoviedb.org/movie/101"

    # Trailer ranking puts Official Trailer before Teaser
    assert len(d["videos"]) == 2
    assert d["videos"][0]["key"] == "trailer1"
    assert "youtube-nocookie.com/embed/trailer1" in d["videos"][0]["embed_url"]

    # Watch providers keep multiple regions independently of ML
    assert "US" in d["watch_providers"]["countries"]
    assert d["watch_providers"]["countries"]["MY"]["flatrate"][0]["name"] == "Netflix"

    # User review HTML stripped cleanly
    assert d["reviews"]["user_review"]["review"] == "Evil is random and relentless."
    assert "bleak masterpiece" in d["reviews"]["wikipedia_reception"]
    assert len(d["reviews"]["tmdb_reviews"]) == 1

    # Crew history finds Fargo (102) by Joel Coen / Roger Deakins / Carter Burwell
    crew_names = {c["name"] for c in d["crew_history"]}
    assert "Joel Coen" in crew_names
    assert "Roger Deakins" in crew_names

    # Related rated splits loved (102) and lower-rated (103)
    loved_ids = [x["tmdb_id"] for x in d["related_rated"]["loved"]]
    disliked_ids = [x["tmdb_id"] for x in d["related_rated"]["disliked"]]
    assert 102 in loved_ids
    assert 103 in disliked_ids

    # Similar unseen recommends Zodiac (201) & Small Town Noir Gem (202), excludes 101/102/103
    best_ids = [x["tmdb_id"] for x in d["similar_unseen"]["best_matches"]]
    gem_ids = [x["tmdb_id"] for x in d["similar_unseen"]["hidden_gems"]]
    assert 201 in best_ids
    assert 202 in gem_ids
    assert 101 not in best_ids and 102 not in best_ids

    # ML breakdown populated
    assert "standard" in d["ml"]["models"]
    assert 0.5 <= d["ml"]["models"]["standard"]["pred_rating"] <= 5.0

    # 2. Trailer endpoint
    r_tr = client.get("/api/title/movie/101/trailer")
    assert r_tr.status_code == 200
    assert r_tr.json()["videos"][0]["key"] == "trailer1"

    # 3. Redirector endpoint (/api/go/{provider})
    r_rt = client.get("/api/go/rt?tmdb_id=101&imdb_id=tt0477348&title=No+Country+for+Old+Men", follow_redirects=False)
    assert r_rt.status_code == 302
    assert r_rt.headers["location"] == "https://www.rottentomatoes.com/m/no_country_for_old_men"

    r_mc = client.get("/api/go/metacritic?tmdb_id=101&imdb_id=tt0477348", follow_redirects=False)
    assert r_mc.status_code == 302
    assert r_mc.headers["location"] == "https://www.metacritic.com/movie/no-country-for-old-men"

    # Fallback URL when offline & uncached
    fallback_rt = resolve_external_link(cfg, "rt", title="Uncached Film", allow_network=False)
    assert fallback_rt == "https://www.rottentomatoes.com/search?search=Uncached%20Film"


def test_rated_library_enrichment_and_mood_rank(tmp_path: Path) -> None:
    cfg = _write_fixture_workspace(tmp_path, with_models=False)
    app = create_app(cfg)
    client = TestClient(app)

    # Rated library endpoint
    r_rated = client.get("/api/rated")
    assert r_rated.status_code == 200
    payload = r_rated.json()
    assert payload["stats"]["total"] == 3
    assert payload["stats"]["liked_count"] == 2
    assert len(payload["items"]) == 3

    # Table row enrichment
    enriched = enrich_table_rows([{"tmdb_id": 201, "tmdb_title": "Zodiac"}], cfg, default_media_type="movie")
    assert enriched[0]["imdb_id"] == "tt0443706"
    assert enriched[0]["runtime_min"] == 157.0

    # Movies endpoint includes enriched imdb_id & runtime_min
    r_mv = client.get("/api/movies?mode=acclaimed")
    assert r_mv.status_code == 200
    mv_rows = r_mv.json()
    assert len(mv_rows) == 1
    assert mv_rows[0]["imdb_id"] == "tt0443706"
    assert mv_rows[0]["runtime_min"] == 157.0

    # Mood rank endpoint (uses cached embeddings + local BAAI model if cached, or fallback stub)
    import src.title_details as td_mod

    orig_loader = td_mod._get_sentence_transformer

    class _StubST:
        def encode(self, texts, **kwargs):
            v = np.zeros((len(texts), 384), dtype=np.float32)
            v[:, 0] = 0.92
            v[:, 1] = 0.39192
            return v

    td_mod._get_sentence_transformer = lambda _: _StubST()
    try:
        r_mood = client.post(
            "/api/mood-rank",
            json={
                "mood": "dark crime investigation",
                "items": [{"tmdb_id": 201, "media_type": "movie", "title": "Zodiac"}],
            },
        )
        assert r_mood.status_code == 200
        scores = r_mood.json()["scores"]
        assert "movie:201" in scores
        assert scores["movie:201"] > 0.9
    finally:
        td_mod._get_sentence_transformer = orig_loader


def test_tmdb_discover_pagination_and_exclusions(tmp_path: Path) -> None:
    cfg = _write_fixture_workspace(tmp_path, with_models=False)
    # Seed letterboxd_master/watched/watchlist parquets and a user rating to exercise exclusion merging
    pd.DataFrame([{"Name": "No Country for Old Men", "Year": 2007}]).to_parquet(
        cfg.data_dir / "letterboxd_master.parquet", index=False
    )
    pd.DataFrame([{"Name": "Fargo", "Year": 1996}]).to_parquet(
        cfg.data_dir / "letterboxd_watched.parquet", index=False
    )
    pd.DataFrame([{"Name": "Severance", "Year": 2022}]).to_parquet(
        cfg.data_dir / "letterboxd_watchlist.parquet", index=False
    )
    cfg_with_key = Settings(
        letterboxd_dir=cfg.letterboxd_dir,
        data_dir=cfg.data_dir,
        models_dir=cfg.models_dir,
        outputs_dir=cfg.outputs_dir,
        plots_dir=cfg.plots_dir,
        tmdb_api_key="dummy-key",
    )

    import src.web as web_mod

    calls: list[int] = []

    class _FakeTMDBClient:
        def __init__(self, api_key: str, base_url: str = "") -> None:
            pass

        def get(self, endpoint: str, params: dict | None = None):
            if endpoint.startswith("/discover/"):
                pg = int((params or {}).get("page", 1))
                calls.append(pg)
                # Return 16 unseen movies + 1 watched ("Fargo") on page 1
                res = [{"id": 102, "title": "Fargo", "release_date": "1996-03-08", "vote_average": 7.9, "vote_count": 7800, "genre_ids": [80]}]
                for k in range(1, 17):
                    tid = 500 + (pg - 1) * 20 + k
                    res.append({"id": tid, "title": f"Cand {tid}", "release_date": "2020-01-01", "vote_average": 7.5, "vote_count": 500, "genre_ids": [53]})
                return {"results": res}
            return {"genres": [{"id": 53, "name": "Thriller"}, {"id": 80, "name": "Crime"}]}

    orig_client = web_mod.TMDBClient
    web_mod.TMDBClient = _FakeTMDBClient
    try:
        from src.user_data import add_user_rating

        add_user_rating(name="User Added Film", year=2024, rating=4.0, tmdb_id=501, media_type="movie", settings=cfg)
        client = TestClient(create_app(cfg_with_key))
        r1 = client.get("/api/tmdb/discover?media_type=movie&genres=53&page=1&limit=10")
        assert r1.status_code == 200
        d1 = r1.json()
        assert len(d1) == 10
        assert all(x["tmdb_id"] not in {102, 501} for x in d1)
        assert calls == [1]

        # Page 2 gets the remaining items from cached discover page 1 + page 2 without re-calling page 1
        r2 = client.get("/api/tmdb/discover?media_type=movie&genres=53&page=2&limit=10")
        assert r2.status_code == 200
        d2 = r2.json()
        assert len(d2) == 10
        ids1 = {x["tmdb_id"] for x in d1}
        ids2 = {x["tmdb_id"] for x in d2}
        assert ids1.isdisjoint(ids2)
        assert calls.count(1) == 1
    finally:
        web_mod.TMDBClient = orig_client


def test_demo_readonly_and_passcode_guard(tmp_path: Path) -> None:
    import base64

    cfg = _write_fixture_workspace(tmp_path, with_models=False)

    # Default local mode: unrestricted
    c_local = TestClient(create_app(cfg))
    r_ov_local = c_local.get("/api/overview")
    assert r_ov_local.status_code == 200
    assert r_ov_local.json()["demo_readonly"] is False
    r_wl_local = c_local.post(
        "/api/watchlist",
        json={"tmdb_id": 201, "media_type": "movie", "name": "Zodiac", "year": 2007},
    )
    assert r_wl_local.status_code == 200

    # Shared demo mode: passcode + read-only guard
    c_demo = TestClient(create_app(cfg, demo_readonly=True, demo_passcode="secret123"))
    r_unauth = c_demo.get("/api/overview")
    assert r_unauth.status_code == 401
    assert "basic" in r_unauth.headers.get("www-authenticate", "").lower()

    bad_hdr = {"Authorization": "Basic " + base64.b64encode(b"guest:wrong").decode()}
    assert c_demo.get("/api/overview", headers=bad_hdr).status_code == 401

    ok_hdr = {"Authorization": "Basic " + base64.b64encode(b"guest:secret123").decode()}
    r_ok = c_demo.get("/api/overview", headers=ok_hdr)
    assert r_ok.status_code == 200
    assert r_ok.json()["demo_readonly"] is True

    # Mutating endpoints are blocked with 403
    assert c_demo.post(
        "/api/rate",
        headers=ok_hdr,
        json={"name": "Zodiac", "year": 2007, "rating": 4.5, "tmdb_id": 201, "media_type": "movie"},
    ).status_code == 403
    assert c_demo.post("/api/retrain", headers=ok_hdr, json={}).status_code == 403
    assert c_demo.delete("/api/watchlist/movie/201", headers=ok_hdr).status_code == 403


