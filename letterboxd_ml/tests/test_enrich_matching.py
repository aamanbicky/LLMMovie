"""Mocked TMDB matching tests covering movie, near-year, TV, and colon-split fallback."""

from __future__ import annotations

from typing import Any

from src.enrich_tmdb import TMDBClient, match_title


class _FakeTMDBClient(TMDBClient):
    def __init__(self, responses: dict[tuple[str, str], dict[str, Any]]) -> None:
        self.api_key = "fake"
        self.base_url = "https://api.themoviedb.org/3"
        self.min_interval = 0.0
        self._last_req_ts = 0.0
        self._responses = responses

    def get(self, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        query = (params or {}).get("query", "")
        has_year = "year" in (params or {}) or "first_air_date_year" in (params or {})
        key = (endpoint, f"{query}|year={has_year}")
        if key in self._responses:
            return self._responses[key]
        return {"results": []}


def test_exact_movie_match() -> None:
    client = _FakeTMDBClient(
        {
            ("/search/movie", "Inception|year=True"): {
                "results": [
                    {
                        "id": 27205,
                        "title": "Inception",
                        "original_title": "Inception",
                        "release_date": "2010-07-15",
                        "popularity": 95.0,
                    }
                ]
            }
        }
    )
    res = match_title(client, "Inception", 2010)
    assert res is not None
    assert res[0] == 27205
    assert res[1] == "movie"
    assert res[3] == "movie_year_search"


def test_relaxed_year_mismatch_movie() -> None:
    client = _FakeTMDBClient(
        {
            ("/search/movie", "Past Lives|year=True"): {"results": []},
            ("/search/movie", "Past Lives|year=False"): {
                "results": [
                    {
                        "id": 666277,
                        "title": "Past Lives",
                        "original_title": "Past Lives",
                        "release_date": "2023-06-02",
                        "popularity": 45.0,
                    }
                ]
            },
        }
    )
    res = match_title(client, "Past Lives", 2024)
    assert res is not None
    assert res[0] == 666277
    assert res[1] == "movie"
    assert res[3] == "movie_relaxed_search"


def test_tv_series_fallback() -> None:
    client = _FakeTMDBClient(
        {
            ("/search/tv", "Chernobyl|year=True"): {
                "results": [
                    {
                        "id": 87108,
                        "name": "Chernobyl",
                        "original_name": "Chernobyl",
                        "first_air_date": "2019-05-06",
                        "popularity": 70.0,
                    }
                ]
            }
        }
    )
    res = match_title(client, "Chernobyl", 2019)
    assert res is not None
    assert res[0] == 87108
    assert res[1] == "tv"
    assert res[3] == "tv_year_search"


def test_colon_split_anthology_fallback() -> None:
    client = _FakeTMDBClient(
        {
            ("/search/tv", "Black Mirror|year=False"): {
                "results": [
                    {
                        "id": 42009,
                        "name": "Black Mirror",
                        "original_name": "Black Mirror",
                        "first_air_date": "2011-12-04",
                        "popularity": 80.0,
                    }
                ]
            }
        }
    )
    res = match_title(client, "Black Mirror: White Christmas", 2014)
    assert res is not None
    assert res[0] == 42009
    assert res[1] == "tv"
    assert res[3] == "tv_series_prefix"
