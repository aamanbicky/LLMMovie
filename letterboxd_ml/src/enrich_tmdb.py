"""TMDB enrichment with 4-pass matching, rate limiting, and resumable JSONL cache."""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from rapidfuzz import fuzz
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import Settings, get_settings
from src.ingest import assign_rating_bin, normalize_title


class _RetryableHTTPError(Exception):
    """Raised on transient TMDB HTTP status codes (429, 5xx)."""


class TMDBClient:
    """Rate-limited, retrying TMDB v3 API client."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.themoviedb.org/3",
        max_rps: float = 28.0,
        session: requests.Session | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("TMDB_API_KEY is required for TMDB enrichment.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.min_interval = 1.0 / max_rps if max_rps > 0 else 0.0
        self._last_req_ts = 0.0
        self._lock = threading.Lock()
        self.session = session or requests.Session()

    def _throttle(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            elapsed = time.monotonic() - self._last_req_ts
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self._last_req_ts = time.monotonic()

    @retry(
        retry=retry_if_exception_type((_RetryableHTTPError, requests.ConnectionError, requests.Timeout)),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=16),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def get(self, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._throttle()
        query = dict(params or {})
        query["api_key"] = self.api_key
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        resp = self.session.get(url, params=query, timeout=20)
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise _RetryableHTTPError(f"TMDB HTTP {resp.status_code} for {endpoint}")
        resp.raise_for_status()
        return resp.json()


def _extract_year(date_str: str | None) -> int | None:
    if not date_str or len(date_str) < 4:
        return None
    try:
        return int(date_str[:4])
    except ValueError:
        return None


def _year_proximity_score(target_year: int | None, cand_year: int | None) -> float:
    if target_year is None or cand_year is None:
        return 50.0
    diff = abs(target_year - cand_year)
    if diff == 0:
        return 100.0
    if diff == 1:
        return 80.0
    if diff == 2:
        return 40.0
    return 0.0


def _score_candidate(
    norm_query: str,
    target_year: int | None,
    cand_title: str,
    cand_orig_title: str,
    cand_year: int | None,
    popularity: float | None,
) -> tuple[float, float, float]:
    sim_main = fuzz.token_sort_ratio(norm_query, normalize_title(cand_title))
    sim_orig = fuzz.token_sort_ratio(norm_query, normalize_title(cand_orig_title))
    title_sim = float(max(sim_main, sim_orig))
    year_score = _year_proximity_score(target_year, cand_year)
    combined = 0.7 * title_sim + 0.3 * year_score
    pop_tie = math.log1p(max(0.0, float(popularity or 0.0)))
    return combined, title_sim, pop_tie


def _pick_best_candidate(
    results: list[dict[str, Any]],
    query_title: str,
    target_year: int | None,
    media_type: str,
) -> tuple[dict[str, Any] | None, float, float]:
    norm_query = normalize_title(query_title)
    best_cand: dict[str, Any] | None = None
    best_key = (-1.0, -1.0)
    best_combined = 0.0
    best_title_sim = 0.0

    title_field = "title" if media_type == "movie" else "name"
    orig_field = "original_title" if media_type == "movie" else "original_name"
    date_field = "release_date" if media_type == "movie" else "first_air_date"

    for cand in results:
        cand_year = _extract_year(cand.get(date_field))
        combined, title_sim, pop_tie = _score_candidate(
            norm_query=norm_query,
            target_year=target_year,
            cand_title=cand.get(title_field, "") or "",
            cand_orig_title=cand.get(orig_field, "") or "",
            cand_year=cand_year,
            popularity=cand.get("popularity"),
        )
        sort_key = (combined, pop_tie)
        if sort_key > best_key:
            best_key = sort_key
            best_cand = cand
            best_combined = combined
            best_title_sim = title_sim

    return best_cand, best_combined, best_title_sim


def match_title(
    client: TMDBClient,
    name: str,
    year: int | None,
) -> tuple[int, str, float, str] | None:
    """Run 4-pass matching against TMDB and return (tmdb_id, media_type, confidence, method)."""
    # Pass 1: Movie exact/near-year search
    params1: dict[str, Any] = {"query": name}
    if year is not None:
        params1["year"] = int(year)
    res1 = client.get("/search/movie", params1).get("results", [])
    cand1, score1, _ = _pick_best_candidate(res1, name, year, "movie")
    if cand1 is not None and score1 >= 82.0:
        return int(cand1["id"]), "movie", round(score1, 2), "movie_year_search"

    # Pass 2: Movie relaxed search (no year filter)
    res2 = client.get("/search/movie", {"query": name}).get("results", [])
    cand2, score2, sim2 = _pick_best_candidate(res2, name, year, "movie")
    if cand2 is not None:
        cand2_year = _extract_year(cand2.get("release_date"))
        year_ok = (
            year is None
            or cand2_year is None
            or abs(year - cand2_year) <= 2
        )
        if sim2 >= 88.0 and year_ok:
            return int(cand2["id"]), "movie", round(score2, 2), "movie_relaxed_search"

    # Pass 3: TV series fallback
    params3: dict[str, Any] = {"query": name}
    if year is not None:
        params3["first_air_date_year"] = int(year)
    res3 = client.get("/search/tv", params3).get("results", [])
    cand3, score3, _ = _pick_best_candidate(res3, name, year, "tv")
    if cand3 is not None and score3 >= 82.0:
        return int(cand3["id"]), "tv", round(score3, 2), "tv_year_search"

    res3_rel = client.get("/search/tv", {"query": name}).get("results", [])
    cand3_rel, score3_rel, sim3_rel = _pick_best_candidate(res3_rel, name, year, "tv")
    if cand3_rel is not None:
        cand3_year = _extract_year(cand3_rel.get("first_air_date"))
        year_ok = year is None or cand3_year is None or abs(year - cand3_year) <= 2
        if sim3_rel >= 88.0 and year_ok:
            return int(cand3_rel["id"]), "tv", round(score3_rel, 2), "tv_relaxed_search"

    # Pass 4: Anthology/episode colon-split fallback
    if ":" in name:
        prefix = name.split(":", 1)[0].strip()
        if prefix:
            res4 = client.get("/search/tv", {"query": prefix}).get("results", [])
            cand4, score4, sim4 = _pick_best_candidate(res4, prefix, None, "tv")
            if cand4 is not None and sim4 >= 88.0:
                return int(cand4["id"]), "tv", round(score4, 2), "tv_series_prefix"

    return None


def hydrate_tmdb_details(
    client: TMDBClient,
    tmdb_id: int,
    media_type: str,
    letterboxd_uri: str = "",
    match_confidence: float = 100.0,
    match_method: str = "direct",
) -> dict[str, Any]:
    """Fetch full movie or TV metadata and normalize into unified schema."""
    detail = client.get(
        f"/{media_type}/{tmdb_id}",
        {"append_to_response": "credits,keywords,external_ids,reviews"},
    )
    credits = detail.get("credits") or {}
    crew = credits.get("crew") or []
    cast = credits.get("cast") or []

    ext_ids = detail.get("external_ids") or {}
    imdb_id = str(ext_ids.get("imdb_id") or detail.get("imdb_id") or "").strip()

    kw_block = detail.get("keywords") or {}
    raw_keywords = kw_block.get("keywords") if media_type == "movie" else kw_block.get("results")
    keywords = [k["name"] for k in (raw_keywords or []) if k.get("name")][:20]

    genres = [g["name"] for g in (detail.get("genres") or []) if g.get("name")]

    cinematographers = [
        c["name"]
        for c in crew
        if c.get("job") in {"Director of Photography", "Cinematography"} and c.get("name")
    ]
    composers = [
        c["name"]
        for c in crew
        if c.get("job") in {"Original Music Composer", "Music", "Theme Song"} and c.get("name")
    ]
    editors = [
        c["name"]
        for c in crew
        if c.get("job") == "Editor" and c.get("name")
    ]

    raw_reviews = (detail.get("reviews") or {}).get("results") or []
    review_snippets: list[str] = []
    for rev in raw_reviews[:3]:
        content = " ".join(str(rev.get("content") or "").split())
        if content:
            review_snippets.append(content[:600])
    tmdb_reviews = " | ".join(review_snippets)

    if media_type == "movie":
        tmdb_title = detail.get("title") or ""
        original_title = detail.get("original_title") or ""
        release_year = _extract_year(detail.get("release_date"))
        runtime_val = detail.get("runtime")
        runtime_min = float(runtime_val) if runtime_val else None
        directors = [c["name"] for c in crew if c.get("job") == "Director" and c.get("name")]
        writers = [
            c["name"]
            for c in crew
            if c.get("job") in {"Writer", "Screenplay"} and c.get("name")
        ]
        budget = detail.get("budget")
        revenue = detail.get("revenue")
    else:
        tmdb_title = detail.get("name") or ""
        original_title = detail.get("original_name") or ""
        release_year = _extract_year(detail.get("first_air_date"))
        ep_runtimes = [r for r in (detail.get("episode_run_time") or []) if r and r > 0]
        runtime_min = float(sum(ep_runtimes) / len(ep_runtimes)) if ep_runtimes else None
        directors = [c["name"] for c in (detail.get("created_by") or []) if c.get("name")]
        if not directors:
            directors = [
                c["name"]
                for c in crew
                if c.get("job") in {"Director", "Series Director"} and c.get("name")
            ][:3]
        writers = [
            c["name"]
            for c in crew
            if c.get("job") in {"Writer", "Screenplay", "Story"} and c.get("name")
        ][:5]
        budget = None
        revenue = None

    top_cast = [c["name"] for c in cast[:5] if c.get("name")]
    prod_countries = [
        c["iso_3166_1"] for c in (detail.get("production_countries") or []) if c.get("iso_3166_1")
    ]
    if not prod_countries and media_type == "tv":
        prod_countries = [c for c in (detail.get("origin_country") or []) if c]

    prod_companies = [
        c["name"] for c in (detail.get("production_companies") or [])[:3] if c.get("name")
    ]

    return {
        "status": "matched",
        "letterboxd_uri": letterboxd_uri,
        "tmdb_id": int(tmdb_id),
        "imdb_id": imdb_id,
        "media_type": media_type,
        "tmdb_title": tmdb_title,
        "original_title": original_title,
        "release_year": release_year,
        "runtime_min": runtime_min,
        "genres": genres,
        "keywords": keywords,
        "overview": detail.get("overview") or "",
        "tagline": detail.get("tagline") or "",
        "tmdb_reviews": tmdb_reviews,
        "directors": list(dict.fromkeys(directors)),
        "writers": list(dict.fromkeys(writers)),
        "cinematographers": list(dict.fromkeys(cinematographers)),
        "composers": list(dict.fromkeys(composers)),
        "editors": list(dict.fromkeys(editors)),
        "top_cast": top_cast,
        "original_language": detail.get("original_language") or "",
        "production_countries": prod_countries,
        "production_companies": prod_companies,
        "vote_average": detail.get("vote_average"),
        "vote_count": detail.get("vote_count"),
        "popularity": detail.get("popularity"),
        "poster_path": detail.get("poster_path") or "",
        "backdrop_path": detail.get("backdrop_path") or "",
        "budget": budget,
        "revenue": revenue,
        "match_confidence": float(match_confidence),
        "match_method": match_method,
    }


def _load_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not cache_path.exists():
        return cache
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            uri = rec.get("letterboxd_uri")
            if uri:
                cache[uri] = rec
    return cache


def _enrich_dataframe(
    df: pd.DataFrame,
    client: TMDBClient,
    cache: dict[str, dict[str, Any]],
    cache_path: Path,
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []

    with cache_path.open("a", encoding="utf-8") as cache_fh:
        for row in df.itertuples(index=False):
            uri = str(getattr(row, "_3", "")) if hasattr(row, "_3") else ""
            # Access via exact column names safely
            row_dict = row._asdict() if hasattr(row, "_asdict") else {}
            uri = str(row_dict.get("Letterboxd URI", uri))
            name = str(row_dict.get("Name", ""))
            raw_year = row_dict.get("Year")
            year = int(raw_year) if pd.notna(raw_year) else None

            cached = cache.get(uri)
            if (
                not force_refresh
                and cached is not None
                and cached.get("status") == "matched"
                and "cinematographers" in cached
                and "imdb_id" in cached
            ):
                records.append(cached)
                continue

            if (
                not force_refresh
                and cached is not None
                and cached.get("status") == "matched"
                and cached.get("tmdb_id") is not None
            ):
                hydrated = hydrate_tmdb_details(
                    client=client,
                    tmdb_id=int(cached["tmdb_id"]),
                    media_type=str(cached.get("media_type") or "movie"),
                    letterboxd_uri=uri,
                    match_confidence=float(cached.get("match_confidence", 100.0)),
                    match_method=str(cached.get("match_method", "cached_rehydrate")),
                )
                cache[uri] = hydrated
                cache_fh.write(json.dumps(hydrated, ensure_ascii=False) + "\n")
                cache_fh.flush()
                records.append(hydrated)
                continue

            match = match_title(client, name=name, year=year)
            if match is None:
                miss_rec = {
                    "status": "unmatched",
                    "letterboxd_uri": uri,
                    "Name": name,
                    "Year": year,
                }
                cache[uri] = miss_rec
                cache_fh.write(json.dumps(miss_rec, ensure_ascii=False) + "\n")
                cache_fh.flush()
                unmatched.append(miss_rec)
                continue

            tmdb_id, media_type, confidence, method = match
            hydrated = hydrate_tmdb_details(
                client=client,
                tmdb_id=tmdb_id,
                media_type=media_type,
                letterboxd_uri=uri,
                match_confidence=confidence,
                match_method=method,
            )
            cache[uri] = hydrated
            cache_fh.write(json.dumps(hydrated, ensure_ascii=False) + "\n")
            cache_fh.flush()
            records.append(hydrated)

    tmdb_df = pd.DataFrame(records)
    if tmdb_df.empty:
        return df.iloc[0:0].copy(), unmatched

    merged = df.merge(
        tmdb_df,
        left_on="Letterboxd URI",
        right_on="letterboxd_uri",
        how="inner",
    )
    return merged, unmatched


def _dedupe_enriched_ratings(df: pd.DataFrame, cfg: Settings) -> pd.DataFrame:
    """Deduplicate enriched ratings on (media_type, tmdb_id) to prevent CV fold leakage."""
    if df.empty or "tmdb_id" not in df.columns or "media_type" not in df.columns:
        return df
    work = df.copy()
    if "Date" in work.columns:
        work = work.sort_values("Date", na_position="first")

    cutoff = pd.Timestamp(cfg.temporal_cutoff)
    keep_rows: list[pd.Series] = []
    for _, grp in work.groupby(["media_type", "tmdb_id"], sort=False, dropna=False):
        row = grp.iloc[-1].copy()
        if len(grp) > 1 and "Rating" in grp.columns:
            methods = set(grp.get("match_method", pd.Series(dtype=str)).astype(str))
            if "tv_series_prefix" in methods:
                avg_rating = float(pd.to_numeric(grp["Rating"], errors="coerce").mean())
                row["Rating"] = avg_rating
                if "is_liked" in grp.columns:
                    row["is_liked"] = bool(grp["is_liked"].astype(bool).any())
                if "Date" in grp.columns:
                    max_date = grp["Date"].max()
                    row["Date"] = max_date
                    if pd.notna(max_date):
                        row["is_live_2026"] = bool(max_date >= cutoff)
                is_liked = bool(row.get("is_liked", False))
                row["is_elite"] = int((avg_rating >= cfg.elite_threshold) or is_liked)
                row["rating_bin"] = assign_rating_bin(avg_rating)
        keep_rows.append(row)

    return pd.DataFrame(keep_rows).reset_index(drop=True)


def _dedupe_enriched_watchlist(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate enriched watchlist on (media_type, tmdb_id), keeping latest."""
    if df.empty or "tmdb_id" not in df.columns or "media_type" not in df.columns:
        return df
    return df.drop_duplicates(subset=["media_type", "tmdb_id"], keep="last").reset_index(drop=True)


def run_enrich(
    settings: Settings | None = None,
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Enrich ratings and watchlist tables via TMDB and persist parquet + unmatched CSV."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()

    ratings_path = cfg.data_dir / "letterboxd_master.parquet"
    watchlist_path = cfg.data_dir / "letterboxd_watchlist.parquet"
    if not ratings_path.exists() or not watchlist_path.exists():
        raise FileNotFoundError("Run ingest before enrich.")

    ratings_df = pd.read_parquet(ratings_path)
    watchlist_df = pd.read_parquet(watchlist_path)

    cache_path = cfg.data_dir / "tmdb_cache.jsonl"
    cache = {} if force_refresh else _load_cache(cache_path)
    if force_refresh and cache_path.exists():
        cache_path.unlink()

    client = TMDBClient(api_key=cfg.tmdb_api_key, base_url=cfg.tmdb_base_url)

    enriched_ratings, unmatched_r = _enrich_dataframe(
        ratings_df, client=client, cache=cache, cache_path=cache_path, force_refresh=force_refresh
    )
    enriched_watchlist, unmatched_w = _enrich_dataframe(
        watchlist_df, client=client, cache=cache, cache_path=cache_path, force_refresh=force_refresh
    )

    enriched_ratings = _dedupe_enriched_ratings(enriched_ratings, cfg)
    enriched_watchlist = _dedupe_enriched_watchlist(enriched_watchlist)

    enriched_ratings.to_parquet(cfg.data_dir / "tmdb_enriched.parquet", index=False)
    enriched_watchlist.to_parquet(cfg.data_dir / "tmdb_watchlist.parquet", index=False)

    all_unmatched = unmatched_r + unmatched_w
    unmatched_df = pd.DataFrame(
        all_unmatched, columns=["status", "letterboxd_uri", "Name", "Year"]
    )
    unmatched_df.to_csv(cfg.outputs_dir / "unmatched_titles.csv", index=False)

    return enriched_ratings, enriched_watchlist


def backfill_candidate_parquets(
    settings: Settings | None = None,
    max_workers: int = 8,
) -> dict[str, int]:
    """Backfill imdb_id, craft crew, and TMDB reviews onto cached candidate pools."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    cfg = settings or get_settings()
    client = TMDBClient(api_key=cfg.tmdb_api_key, base_url=cfg.tmdb_base_url)
    pool_files = [
        ("tmdb_movie_candidates.parquet", "movie"),
        ("tmdb_tv_candidates.parquet", "tv"),
        ("tmdb_movie_gems.parquet", "movie"),
        ("tmdb_tv_gems.parquet", "tv"),
    ]
    updated_counts: dict[str, int] = {}
    for fname, default_mtype in pool_files:
        path = cfg.data_dir / fname
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        needs_backfill = (
            "cinematographers" not in df.columns
            or "imdb_id" not in df.columns
            or df["imdb_id"].isna().any()
        )
        if not needs_backfill:
            updated_counts[fname] = 0
            continue

        rows: list[dict[str, Any]] = []
        items = [
            (int(row["tmdb_id"]), str(row.get("media_type") or default_mtype))
            for _, row in df.iterrows()
            if pd.notna(row.get("tmdb_id"))
        ]
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(hydrate_tmdb_details, client, tid, mtype) for tid, mtype in items]
            for fut in as_completed(futures):
                try:
                    rows.append(fut.result())
                except Exception:
                    continue
        if rows:
            pd.DataFrame(rows).to_parquet(path, index=False)
        updated_counts[fname] = len(rows)
    return updated_counts
