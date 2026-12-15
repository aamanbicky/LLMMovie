"""On-demand title detail aggregation, trailer ranking, external links, ML explanations, and similarity."""

from __future__ import annotations

import html
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import joblib
import numpy as np
import pandas as pd
import requests

from src.cf_movielens import load_movielens_lookup
from src.config import Settings, get_mode_paths, get_settings
from src.enrich_external import (
    WIKIDATA_SPARQL_URL,
    ensure_imdb_ratings,
    fetch_omdb_batch,
    fetch_wikipedia_reception_batch,
)
from src.enrich_tmdb import TMDBClient
from src.features import (
    PROBE_COLS,
    _get_sentence_transformer,
    _to_list,
    build_feature_matrix_df,
    build_reception_text,
    build_semantic_text,
    compute_probe_scores,
    get_active_probe_labels,
    get_transformed_feature_names,
)
from src.feedback import hidden_ids
from src.ingest import normalize_title
from src.recommend import _humanize_feature, build_driver_labels, compute_ensemble_contributions
from src.user_data import get_user_rated_keys, get_user_watchlist_items

_CACHE_LOCK = threading.Lock()
_CATALOG_CACHE: dict[str, Any] = {}
_USER_AGENT = "LetterboxdML/1.0 (personal taste recommender; local research)"
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _clean_json_val(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if (np.isnan(f) or np.isinf(f)) else f
    if isinstance(v, np.ndarray):
        return [_clean_json_val(x) for x in v.tolist()]
    if isinstance(v, list):
        return [_clean_json_val(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _clean_json_val(val) for k, val in v.items()}
    if isinstance(v, pd.Timestamp):
        return v.isoformat()[:10]
    try:
        if pd.isna(v):
            return None
    except Exception:
        pass
    return v


def _safe_float(v: Any) -> float | None:
    val = _clean_json_val(v)
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _safe_int(v: Any) -> int | None:
    f = _safe_float(v)
    return int(round(f)) if f is not None else None


def _clean_review_text(raw: Any) -> str:
    if not raw or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    s = html.unescape(str(raw))
    s = _HTML_TAG_RE.sub(" ", s)
    return " ".join(s.split())


def _read_jsonl_map(path: Path, key_fn: Any) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = key_fn(rec)
            if k:
                out[str(k)] = rec
    return out


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _CACHE_LOCK:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _extract_year(date_str: str | None) -> int | None:
    if not date_str or len(str(date_str)) < 4:
        return None
    try:
        return int(str(date_str)[:4])
    except ValueError:
        return None


def _load_letterboxd_reviews(cfg: Settings) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, int | None], dict[str, Any]]]:
    by_uri: dict[str, dict[str, Any]] = {}
    by_title: dict[tuple[str, int | None], dict[str, Any]] = {}
    rev_path = cfg.letterboxd_dir / "reviews.csv"
    if not rev_path.exists():
        return by_uri, by_title
    try:
        df = pd.read_csv(rev_path, encoding="utf-8-sig")
    except Exception:
        return by_uri, by_title
    for _, row in df.iterrows():
        txt = _clean_review_text(row.get("Review"))
        if not txt:
            continue
        item = {
            "review": txt,
            "date": str(row.get("Date") or ""),
            "watched_date": str(row.get("Watched Date") or "") if pd.notna(row.get("Watched Date")) else "",
            "rating": _safe_float(row.get("Rating")),
            "rewatch": str(row.get("Rewatch") or "").strip().lower() == "yes",
            "tags": str(row.get("Tags") or "") if pd.notna(row.get("Tags")) else "",
            "letterboxd_uri": str(row.get("Letterboxd URI") or "").strip(),
        }
        uri = item["letterboxd_uri"]
        if uri:
            by_uri[uri] = item
        norm = normalize_title(str(row.get("Name") or ""))
        yr = _safe_int(row.get("Year"))
        if norm:
            by_title[(norm, yr)] = item
            by_title.setdefault((norm, None), item)
    return by_uri, by_title


def _build_local_index(cfg: Settings) -> dict[str, Any]:
    """Build lightweight local metadata index across parquets, CSVs, and JSONL caches."""
    key_files = [
        cfg.data_dir / "tmdb_enriched.parquet",
        cfg.data_dir / "tmdb_watchlist.parquet",
        cfg.data_dir / "tmdb_movie_candidates.parquet",
        cfg.data_dir / "tmdb_movie_gems.parquet",
        cfg.data_dir / "tmdb_tv_candidates.parquet",
        cfg.data_dir / "tmdb_tv_gems.parquet",
        cfg.data_dir / "user_ratings.csv",
        cfg.data_dir / "user_likes.csv",
        cfg.data_dir / "user_watchlist.csv",
        cfg.data_dir / "tmdb_detail_cache.jsonl",
        cfg.data_dir / "omdb_cache.jsonl",
        cfg.data_dir / "wiki_reception_cache.jsonl",
    ]
    sig = tuple((p.stat().st_mtime_ns if p.exists() else 0) for p in key_files)
    cached = _CATALOG_CACHE.get(str(cfg.data_dir))
    if cached and cached.get("sig") == sig:
        return cached

    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    rated_map: dict[tuple[str, int], dict[str, Any]] = {}
    wl_map: dict[tuple[str, int], dict[str, Any]] = {}

    def _merge_row(mtype: str, tid: int, rec: dict[str, Any], target: dict[tuple[str, int], dict[str, Any]]) -> None:
        k = (mtype, tid)
        existing = target.get(k, {})
        merged = dict(existing)
        for col, val in rec.items():
            clean_v = _clean_json_val(val)
            if clean_v is None:
                continue
            if isinstance(clean_v, str) and not clean_v.strip():
                continue
            if isinstance(clean_v, list) and len(clean_v) == 0 and col in existing:
                continue
            merged[col] = clean_v
        merged["tmdb_id"] = tid
        merged["media_type"] = mtype
        target[k] = merged

    pool_specs = [
        ("tmdb_tv_gems.parquet", "tv", "tv_gem"),
        ("tmdb_tv_candidates.parquet", "tv", "tv"),
        ("tmdb_movie_gems.parquet", "movie", "gem"),
        ("tmdb_movie_candidates.parquet", "movie", "candidate"),
        ("tmdb_watchlist.parquet", "movie", "watchlist"),
        ("tmdb_enriched.parquet", "movie", "rated"),
    ]
    for fname, def_mt, src in pool_specs:
        pq = cfg.data_dir / fname
        if not pq.exists():
            continue
        df = pd.read_parquet(pq)
        for row in df.to_dict(orient="records"):
            tid = _safe_int(row.get("tmdb_id"))
            if tid is None:
                continue
            mt = str(row.get("media_type") or def_mt)
            if mt not in {"movie", "tv"}:
                mt = def_mt
            row["catalog_source"] = row.get("source") or src
            for list_col in ("genres", "keywords", "directors", "writers", "cinematographers", "composers", "editors", "top_cast", "production_countries", "production_companies"):
                if list_col in row:
                    row[list_col] = _to_list(row[list_col])
            _merge_row(mt, tid, row, by_key)
            if src == "rated":
                _merge_row(mt, tid, row, rated_map)
            elif src == "watchlist":
                _merge_row(mt, tid, row, wl_map)

    # Supplement with detail cache poster_path/backdrop_path/runtime/imdb_id
    detail_cache = _read_jsonl_map(
        cfg.data_dir / "tmdb_detail_cache.jsonl",
        lambda r: f"{r.get('media_type', 'movie')}:{r.get('tmdb_id')}" if r.get("tmdb_id") is not None else "",
    )
    for k_str, det in detail_cache.items():
        if ":" not in k_str:
            continue
        mt, tid_s = k_str.split(":", 1)
        tid = _safe_int(tid_s)
        if tid is None:
            continue
        _merge_row(mt, tid, det, by_key)

    # Supplement user_ratings.csv & user_watchlist.csv
    title_to_key: dict[tuple[str, int | None], tuple[str, int]] = {}
    for k_item, v_item in by_key.items():
        nt = normalize_title(str(v_item.get("tmdb_title") or v_item.get("Name") or ""))
        yr_v = _safe_int(v_item.get("release_year") or v_item.get("Year"))
        if nt:
            title_to_key.setdefault((nt, yr_v), k_item)
            title_to_key.setdefault((nt, None), k_item)

    tmdb_uri_cache = _read_jsonl_map(cfg.data_dir / "tmdb_cache.jsonl", lambda r: r.get("letterboxd_uri"))
    for uri_k, t_rec in tmdb_uri_cache.items():
        if t_rec.get("status") == "matched" and t_rec.get("tmdb_id") is not None:
            _merge_row(str(t_rec.get("media_type") or "movie"), int(t_rec["tmdb_id"]), t_rec, by_key)

    ur_path = cfg.data_dir / "user_ratings.csv"
    if ur_path.exists():
        ur_df = pd.read_csv(ur_path, encoding="utf-8-sig")
        likes_uris: set[str] = set()
        ul_path = cfg.data_dir / "user_likes.csv"
        if ul_path.exists():
            ul_df = pd.read_csv(ul_path, encoding="utf-8-sig")
            likes_uris = set(ul_df["Letterboxd URI"].dropna().astype(str))
        for row in ur_df.to_dict(orient="records"):
            uri = str(row.get("Letterboxd URI") or "")
            mt, tid = None, None
            parts = uri.split(":")
            if len(parts) == 3 and parts[0] == "tmdb":
                mt = parts[1]
                tid = _safe_int(parts[2])
            elif uri in tmdb_uri_cache and tmdb_uri_cache[uri].get("tmdb_id") is not None:
                mt = str(tmdb_uri_cache[uri].get("media_type") or "movie")
                tid = _safe_int(tmdb_uri_cache[uri].get("tmdb_id"))
            else:
                nt = normalize_title(str(row.get("Name") or ""))
                yr_u = _safe_int(row.get("Year"))
                matched_k = title_to_key.get((nt, yr_u)) or title_to_key.get((nt, None))
                if matched_k:
                    mt, tid = matched_k
            if tid is not None and mt in {"movie", "tv"}:
                rec = {
                    "Name": row.get("Name"),
                    "Year": _safe_int(row.get("Year")),
                    "Rating": _safe_float(row.get("Rating")),
                    "Date": str(row.get("Date") or ""),
                    "Letterboxd URI": uri,
                    "is_liked": uri in likes_uris,
                }
                _merge_row(mt, tid, rec, rated_map)
                _merge_row(mt, tid, rec, by_key)

    for uw in get_user_watchlist_items(cfg):
        tid = _safe_int(uw.get("tmdb_id"))
        if tid is None:
            continue
        mt = str(uw.get("media_type") or "movie")
        _merge_row(mt, tid, uw, wl_map)
        _merge_row(mt, tid, uw, by_key)

    omdb_cache = _read_jsonl_map(cfg.data_dir / "omdb_cache.jsonl", lambda r: r.get("imdb_id"))
    wiki_cache = _read_jsonl_map(cfg.data_dir / "wiki_reception_cache.jsonl", lambda r: r.get("imdb_id"))
    rev_by_uri, rev_by_title = _load_letterboxd_reviews(cfg)

    # Pre-index crew -> rated films once per cache refresh for O(1) modal crew history lookup
    crew_index: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r_item in rated_map.values():
        film_entry = {
            "tmdb_id": _safe_int(r_item.get("tmdb_id")),
            "media_type": str(r_item.get("media_type") or "movie"),
            "title": str(r_item.get("tmdb_title") or r_item.get("Name") or ""),
            "year": _safe_int(r_item.get("release_year") or r_item.get("Year")),
            "rating": _safe_float(r_item.get("Rating")),
            "is_liked": bool(r_item.get("is_liked", False)),
        }
        for col in ("directors", "writers", "cinematographers", "composers", "top_cast"):
            seen_in_film: set[str] = set()
            for person in _to_list(r_item.get(col)):
                norm_p = person.strip().lower()
                if norm_p and norm_p not in seen_in_film:
                    seen_in_film.add(norm_p)
                    crew_index.setdefault((col, norm_p), []).append(film_entry)

    idx = {
        "sig": sig,
        "by_key": by_key,
        "rated_map": rated_map,
        "wl_map": wl_map,
        "crew_index": crew_index,
        "detail_cache": detail_cache,
        "omdb_cache": omdb_cache,
        "wiki_cache": wiki_cache,
        "rev_by_uri": rev_by_uri,
        "rev_by_title": rev_by_title,
    }
    _CATALOG_CACHE[str(cfg.data_dir)] = idx
    return idx


def enrich_table_rows(
    rows: list[dict[str, Any]],
    cfg: Settings,
    default_media_type: str = "movie",
) -> list[dict[str, Any]]:
    """Attach imdb_id, runtime_min, letterboxd_uri, and cached poster_url onto table rows."""
    if not rows:
        return rows
    idx = _build_local_index(cfg)
    by_key = idx["by_key"]
    enriched: list[dict[str, Any]] = []
    for row in rows:
        out = dict(row)
        tid = _safe_int(out.get("tmdb_id"))
        mt = str(out.get("media_type") or default_media_type)
        out["media_type"] = mt
        if tid is not None and (mt, tid) in by_key:
            meta = by_key[(mt, tid)]
            if not out.get("imdb_id") and meta.get("imdb_id"):
                out["imdb_id"] = meta["imdb_id"]
            if out.get("runtime_min") is None and meta.get("runtime_min") is not None:
                out["runtime_min"] = meta["runtime_min"]
            if not out.get("letterboxd_uri"):
                lb = meta.get("Letterboxd URI") or meta.get("letterboxd_uri")
                if lb and str(lb).startswith("http"):
                    out["letterboxd_uri"] = str(lb)
            if not out.get("poster_url") and meta.get("poster_path"):
                out["poster_url"] = f"https://image.tmdb.org/t/p/w185{meta['poster_path']}"
            if not out.get("overview") and meta.get("overview"):
                out["overview"] = str(meta["overview"])[:200]
        if not out.get("letterboxd_uri"):
            raw_lb = out.get("Letterboxd URI")
            if raw_lb and str(raw_lb).startswith("http"):
                out["letterboxd_uri"] = str(raw_lb)
        enriched.append(out)
    return enriched


def _rank_videos(raw_videos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank YouTube trailers/teasers cleanly so official trailers come first."""
    type_priority = {
        "Trailer": 0,
        "Teaser": 1,
        "Clip": 2,
        "Featurette": 3,
        "Behind the Scenes": 4,
        "Bloopers": 5,
    }
    yt = [v for v in raw_videos if v.get("site") == "YouTube" and v.get("key")]
    yt.sort(
        key=lambda v: (
            type_priority.get(str(v.get("type") or ""), 9),
            0 if v.get("official") else 1,
            0 if "official" in str(v.get("name") or "").lower() else 1,
            0 if v.get("iso_639_1") == "en" else 1,
        )
    )
    out: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for v in yt:
        key = str(v["key"])
        if key in seen_keys:
            continue
        seen_keys.add(key)
        out.append(
            {
                "key": key,
                "name": str(v.get("name") or "Video"),
                "type": str(v.get("type") or "Video"),
                "official": bool(v.get("official", False)),
                "published_at": str(v.get("published_at") or "")[:10],
                "embed_url": f"https://www.youtube-nocookie.com/embed/{key}?autoplay=1&rel=0",
                "watch_url": f"https://www.youtube.com/watch?v={key}",
            }
        )
        if len(out) >= 8:
            break
    return out


def _normalize_watch_providers(raw_wp: dict[str, Any]) -> dict[str, Any]:
    results = (raw_wp or {}).get("results") or {}
    countries: dict[str, dict[str, Any]] = {}

    def _map_list(items: Any) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        seen: set[str] = set()
        for it in items or []:
            name = str(it.get("provider_name") or "").strip()
            if not name or name in seen:
                continue
            seen.add(name)
            logo = it.get("logo_path")
            out.append(
                {
                    "name": name,
                    "logo_url": f"https://image.tmdb.org/t/p/w92{logo}" if logo else "",
                }
            )
        return out

    for code, bucket in results.items():
        if not isinstance(bucket, dict):
            continue
        flatrate = _map_list(bucket.get("flatrate"))
        free = _map_list(bucket.get("free")) + _map_list(bucket.get("ads"))
        rent = _map_list(bucket.get("rent"))
        buy = _map_list(bucket.get("buy"))
        if not (flatrate or free or rent or buy):
            continue
        countries[str(code).upper()] = {
            "link": str(bucket.get("link") or ""),
            "flatrate": flatrate,
            "free": free,
            "rent": rent,
            "buy": buy,
        }
    return {
        "countries": countries,
        "available_countries": sorted(countries.keys()),
    }


def _parse_tmdb_extended(detail: dict[str, Any], tmdb_id: int, media_type: str) -> dict[str, Any]:
    credits = detail.get("credits") or {}
    crew = credits.get("crew") or []
    cast = credits.get("cast") or []
    ext_ids = detail.get("external_ids") or {}
    imdb_id = str(ext_ids.get("imdb_id") or detail.get("imdb_id") or "").strip()

    kw_block = detail.get("keywords") or {}
    raw_keywords = kw_block.get("keywords") if media_type == "movie" else kw_block.get("results")
    keywords = [k["name"] for k in (raw_keywords or []) if k.get("name")][:25]
    genres = [g["name"] for g in (detail.get("genres") or []) if g.get("name")]

    cinematographers = list(dict.fromkeys(
        c["name"] for c in crew
        if c.get("job") in {"Director of Photography", "Cinematography"} and c.get("name")
    ))
    composers = list(dict.fromkeys(
        c["name"] for c in crew
        if c.get("job") in {"Original Music Composer", "Music", "Theme Song"} and c.get("name")
    ))
    editors = list(dict.fromkeys(
        c["name"] for c in crew if c.get("job") == "Editor" and c.get("name")
    ))

    if media_type == "movie":
        title = detail.get("title") or ""
        original_title = detail.get("original_title") or ""
        release_date = detail.get("release_date") or ""
        release_year = _extract_year(release_date)
        runtime_val = detail.get("runtime")
        runtime_min = float(runtime_val) if runtime_val else None
        directors = list(dict.fromkeys(
            c["name"] for c in crew if c.get("job") == "Director" and c.get("name")
        ))
        writers = list(dict.fromkeys(
            c["name"] for c in crew if c.get("job") in {"Writer", "Screenplay"} and c.get("name")
        ))
        budget = _safe_int(detail.get("budget"))
        revenue = _safe_int(detail.get("revenue"))
        seasons = None
        episodes = None
    else:
        title = detail.get("name") or ""
        original_title = detail.get("original_name") or ""
        release_date = detail.get("first_air_date") or ""
        release_year = _extract_year(release_date)
        ep_runtimes = [r for r in (detail.get("episode_run_time") or []) if r and r > 0]
        runtime_min = float(sum(ep_runtimes) / len(ep_runtimes)) if ep_runtimes else None
        directors = list(dict.fromkeys(
            c["name"] for c in (detail.get("created_by") or []) if c.get("name")
        ))
        if not directors:
            directors = list(dict.fromkeys(
                c["name"] for c in crew if c.get("job") in {"Director", "Series Director"} and c.get("name")
            ))[:3]
        writers = list(dict.fromkeys(
            c["name"] for c in crew if c.get("job") in {"Writer", "Screenplay", "Story"} and c.get("name")
        ))[:5]
        budget = None
        revenue = None
        seasons = _safe_int(detail.get("number_of_seasons"))
        episodes = _safe_int(detail.get("number_of_episodes"))

    cast_detailed = []
    for c in cast[:12]:
        if not c.get("name"):
            continue
        prof = c.get("profile_path")
        cast_detailed.append({
            "name": str(c["name"]),
            "character": str(c.get("character") or ""),
            "profile_url": f"https://image.tmdb.org/t/p/w185{prof}" if prof else "",
        })

    raw_reviews = (detail.get("reviews") or {}).get("results") or []
    tmdb_reviews_list = []
    review_snippets = []
    for rev in raw_reviews[:6]:
        content = _clean_review_text(rev.get("content"))
        if not content:
            continue
        author_det = rev.get("author_details") or {}
        tmdb_reviews_list.append({
            "author": str(rev.get("author") or author_det.get("username") or "TMDB User"),
            "rating": _safe_float(author_det.get("rating")),
            "created_at": str(rev.get("created_at") or "")[:10],
            "content": content[:2200],
            "url": str(rev.get("url") or ""),
        })
        if len(review_snippets) < 3:
            review_snippets.append(content[:600])

    raw_recs = (detail.get("recommendations") or {}).get("results") or []
    tmdb_recs = []
    for item in raw_recs[:12]:
        rtid = _safe_int(item.get("id"))
        if rtid is None:
            continue
        rmt = str(item.get("media_type") or media_type)
        rtitle = item.get("title") or item.get("name") or ""
        ryear = _extract_year(item.get("release_date") or item.get("first_air_date"))
        rposter = item.get("poster_path")
        tmdb_recs.append({
            "tmdb_id": rtid,
            "media_type": rmt,
            "title": str(rtitle),
            "year": ryear,
            "vote_average": _safe_float(item.get("vote_average")),
            "vote_count": _safe_int(item.get("vote_count")),
            "poster_url": f"https://image.tmdb.org/t/p/w185{rposter}" if rposter else "",
            "overview": str(item.get("overview") or "")[:180],
        })

    prod_countries = [
        c["iso_3166_1"] for c in (detail.get("production_countries") or []) if c.get("iso_3166_1")
    ]
    if not prod_countries and media_type == "tv":
        prod_countries = [c for c in (detail.get("origin_country") or []) if c]
    prod_companies = [
        c["name"] for c in (detail.get("production_companies") or [])[:4] if c.get("name")
    ]

    poster_path = str(detail.get("poster_path") or "")
    backdrop_path = str(detail.get("backdrop_path") or "")

    return {
        "tmdb_id": int(tmdb_id),
        "media_type": media_type,
        "imdb_id": imdb_id,
        "tmdb_title": title,
        "original_title": original_title,
        "release_date": release_date,
        "release_year": release_year,
        "runtime_min": runtime_min,
        "number_of_seasons": seasons,
        "number_of_episodes": episodes,
        "status": str(detail.get("status") or ""),
        "genres": genres,
        "keywords": keywords,
        "overview": str(detail.get("overview") or ""),
        "tagline": str(detail.get("tagline") or ""),
        "directors": directors,
        "writers": writers,
        "cinematographers": cinematographers,
        "composers": composers,
        "editors": editors,
        "top_cast": [c["name"] for c in cast_detailed[:5]],
        "cast_detailed": cast_detailed,
        "original_language": str(detail.get("original_language") or ""),
        "production_countries": prod_countries,
        "production_companies": prod_companies,
        "vote_average": _safe_float(detail.get("vote_average")),
        "vote_count": _safe_int(detail.get("vote_count")),
        "popularity": _safe_float(detail.get("popularity")),
        "budget": budget,
        "revenue": revenue,
        "poster_path": poster_path,
        "backdrop_path": backdrop_path,
        "tmdb_reviews": " | ".join(review_snippets),
        "tmdb_reviews_list": tmdb_reviews_list,
        "videos": _rank_videos((detail.get("videos") or {}).get("results") or []),
        "watch_providers": _normalize_watch_providers(detail.get("watch/providers") or {}),
        "tmdb_recommendations": tmdb_recs,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }


def fetch_extended_tmdb_details(
    cfg: Settings,
    media_type: str,
    tmdb_id: int,
    force_refresh: bool = False,
) -> dict[str, Any] | None:
    """Fetch and cache full TMDB details including videos, watch providers, cast, and recommendations."""
    cache_path = cfg.data_dir / "tmdb_detail_cache.jsonl"
    idx = _build_local_index(cfg)
    cache_key = f"{media_type}:{int(tmdb_id)}"
    cached = idx["detail_cache"].get(cache_key)
    if cached and not force_refresh:
        fetched_at = cached.get("fetched_at")
        stale = False
        if fetched_at:
            try:
                age_days = (datetime.now(timezone.utc) - datetime.fromisoformat(str(fetched_at))).days
                stale = age_days > 14
            except Exception:
                stale = False
        if not stale:
            return cached

    if not cfg.tmdb_api_key:
        return cached

    try:
        client = TMDBClient(api_key=cfg.tmdb_api_key, base_url=cfg.tmdb_base_url)
        raw = client.get(
            f"/{media_type}/{int(tmdb_id)}",
            {
                "append_to_response": (
                    "credits,keywords,external_ids,reviews,videos,watch/providers,recommendations"
                )
            },
        )
        parsed = _parse_tmdb_extended(raw, tmdb_id=int(tmdb_id), media_type=media_type)
        _append_jsonl(cache_path, parsed)
        idx["detail_cache"][cache_key] = parsed
        return parsed
    except Exception:
        return cached


def _wikidata_resolve_links(imdb_id: str) -> dict[str, str]:
    """Query Wikidata SPARQL by IMDb ID for Rotten Tomatoes, Metacritic, Letterboxd & Wikipedia slugs."""
    if not imdb_id or not imdb_id.startswith("tt"):
        return {}
    query = (
        "SELECT ?rt ?mc ?lb ?wiki WHERE { "
        f'?item wdt:P345 "{imdb_id}" . '
        "OPTIONAL { ?item wdt:P1258 ?rt . } "
        "OPTIONAL { ?item wdt:P1712 ?mc . } "
        "OPTIONAL { ?item wdt:P6127 ?lb . } "
        "OPTIONAL { ?art schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?wiki . } "
        "} LIMIT 1"
    )
    try:
        resp = requests.get(
            WIKIDATA_SPARQL_URL,
            params={"query": query, "format": "json"},
            headers={"User-Agent": _USER_AGENT},
            timeout=3.0,
        )
        if resp.status_code != 200:
            return {}
        bindings = resp.json().get("results", {}).get("bindings", [])
        if not bindings:
            return {}
        row = bindings[0]
        return {
            "imdb_id": imdb_id,
            "rt_id": str(row.get("rt", {}).get("value") or "").strip(),
            "mc_id": str(row.get("mc", {}).get("value") or "").strip(),
            "lb_id": str(row.get("lb", {}).get("value") or "").strip(),
            "wiki_title": str(row.get("wiki", {}).get("value") or "").strip(),
            "resolved_at": datetime.now(timezone.utc).isoformat(),
        }
    except Exception:
        return {}


def _format_wikidata_links(
    wd: dict[str, str],
    *,
    tmdb_id: int | None,
    media_type: str,
    imdb_id: str,
    title: str,
    letterboxd_uri: str = "",
) -> dict[str, str]:
    links: dict[str, str] = {}
    q_title = quote(title or "")

    if imdb_id.startswith("tt"):
        links["imdb"] = f"https://www.imdb.com/title/{imdb_id}/"
    elif title:
        links["imdb"] = f"https://www.imdb.com/find/?q={q_title}"

    if tmdb_id is not None:
        links["tmdb"] = f"https://www.themoviedb.org/{media_type}/{int(tmdb_id)}"

    if letterboxd_uri and letterboxd_uri.startswith("http"):
        links["letterboxd"] = letterboxd_uri
    elif wd.get("lb_id"):
        links["letterboxd"] = f"https://letterboxd.com/film/{wd['lb_id'].strip('/')}/"
    elif tmdb_id is not None and media_type == "movie":
        links["letterboxd"] = f"https://letterboxd.com/tmdb/{int(tmdb_id)}/"
    elif imdb_id.startswith("tt") and media_type == "movie":
        links["letterboxd"] = f"https://letterboxd.com/imdb/{imdb_id}/"
    elif title:
        links["letterboxd"] = f"https://letterboxd.com/search/{q_title}/"

    rt_id = wd.get("rt_id", "").lstrip("/")
    if rt_id:
        if not (rt_id.startswith("m/") or rt_id.startswith("tv/")):
            rt_id = f"{'tv' if media_type == 'tv' else 'm'}/{rt_id}"
        links["rt"] = f"https://www.rottentomatoes.com/{rt_id}"
    elif title:
        links["rt"] = f"https://www.rottentomatoes.com/search?search={q_title}"

    mc_id = wd.get("mc_id", "").lstrip("/")
    if mc_id:
        if not (mc_id.startswith("movie/") or mc_id.startswith("tv/")):
            mc_id = f"{'tv' if media_type == 'tv' else 'movie'}/{mc_id}"
        links["metacritic"] = f"https://www.metacritic.com/{mc_id}"
    elif title:
        links["metacritic"] = f"https://www.metacritic.com/search/{q_title}/"

    wiki_title = wd.get("wiki_title", "").strip()
    if wiki_title:
        links["wikipedia"] = f"https://en.wikipedia.org/wiki/{quote(wiki_title.replace(' ', '_'))}"

    return links


def resolve_external_link(
    cfg: Settings,
    provider: str,
    *,
    tmdb_id: int | None = None,
    media_type: str = "movie",
    imdb_id: str = "",
    title: str = "",
    letterboxd_uri: str = "",
    allow_network: bool = True,
) -> str:
    """Resolve direct external page URL for imdb, rt, metacritic, tmdb, letterboxd, or wikipedia."""
    idx = _build_local_index(cfg)
    if tmdb_id is not None and (media_type, int(tmdb_id)) in idx["by_key"]:
        local = idx["by_key"][(media_type, int(tmdb_id))]
        if not imdb_id:
            imdb_id = str(local.get("imdb_id") or "").strip()
        if not title:
            title = str(local.get("tmdb_title") or local.get("Name") or "").strip()
        if not letterboxd_uri:
            lb = str(local.get("Letterboxd URI") or local.get("letterboxd_uri") or "").strip()
            if lb.startswith("http"):
                letterboxd_uri = lb

    if not imdb_id and tmdb_id is not None and allow_network and cfg.tmdb_api_key:
        det = fetch_extended_tmdb_details(cfg, media_type, int(tmdb_id))
        if det:
            imdb_id = str(det.get("imdb_id") or "").strip()
            if not title:
                title = str(det.get("tmdb_title") or "").strip()

    ext_cache_path = cfg.data_dir / "external_links_cache.jsonl"
    ext_cache = _read_jsonl_map(ext_cache_path, lambda r: r.get("imdb_id"))
    wd = ext_cache.get(imdb_id, {}) if imdb_id else {}
    wiki_rec = idx["wiki_cache"].get(imdb_id, {}) if imdb_id else {}
    if wiki_rec.get("wiki_title") and not wd.get("wiki_title"):
        wd = {**wd, "wiki_title": str(wiki_rec["wiki_title"])}

    needs_wd = (
        allow_network
        and imdb_id.startswith("tt")
        and provider in {"rt", "metacritic", "letterboxd", "wikipedia"}
        and imdb_id not in ext_cache
    )
    if needs_wd:
        fetched = _wikidata_resolve_links(imdb_id)
        if fetched:
            if wiki_rec.get("wiki_title") and not fetched.get("wiki_title"):
                fetched["wiki_title"] = str(wiki_rec["wiki_title"])
            _append_jsonl(ext_cache_path, fetched)
            wd = fetched

    links = _format_wikidata_links(
        wd,
        tmdb_id=tmdb_id,
        media_type=media_type,
        imdb_id=imdb_id,
        title=title,
        letterboxd_uri=letterboxd_uri,
    )
    if provider in links:
        return links[provider]
    if title:
        return f"https://www.google.com/search?q={quote(title + ' ' + provider)}"
    return "https://www.themoviedb.org/"


def _get_cached_links_only(
    cfg: Settings,
    *,
    tmdb_id: int | None,
    media_type: str,
    imdb_id: str,
    title: str,
    letterboxd_uri: str,
) -> dict[str, str]:
    idx = _build_local_index(cfg)
    ext_cache = _read_jsonl_map(cfg.data_dir / "external_links_cache.jsonl", lambda r: r.get("imdb_id"))
    wd = dict(ext_cache.get(imdb_id, {})) if imdb_id else {}
    wiki_rec = idx["wiki_cache"].get(imdb_id, {}) if imdb_id else {}
    if wiki_rec.get("wiki_title") and not wd.get("wiki_title"):
        wd["wiki_title"] = str(wiki_rec["wiki_title"])
    links = _format_wikidata_links(
        wd,
        tmdb_id=tmdb_id,
        media_type=media_type,
        imdb_id=imdb_id,
        title=title,
        letterboxd_uri=letterboxd_uri,
    )
    # Point RT/Metacritic through /api/go when exact Wikidata slug isn't cached yet
    q_params = f"tmdb_id={tmdb_id or ''}&media_type={quote(media_type)}&imdb_id={quote(imdb_id)}&title={quote(title)}"
    if not wd.get("rt_id"):
        links["rt"] = f"/api/go/rt?{q_params}"
    if not wd.get("mc_id"):
        links["metacritic"] = f"/api/go/metacritic?{q_params}"
    return links


def _explain_single_prediction(
    reg_model: Any,
    X_row: pd.DataFrame,
    custom_labels: dict[str, str],
    top_n: int = 5,
) -> dict[str, Any]:
    """Extract positive drivers and negative drags from the full ensemble (linear + LightGBM TreeSHAP)."""
    res = compute_ensemble_contributions(reg_model, X_row)
    if res is None:
        return {"positive": [], "negative": []}
    names, contribs_mat = res
    contribs = contribs_mat[0]

    grouped: dict[str, float] = {}
    for raw_name, c_val in zip(names, contribs):
        if raw_name.endswith("_missing") or raw_name == "is_live_calibration":
            continue
        label = _humanize_feature(raw_name, custom_labels=custom_labels)
        grouped[label] = grouped.get(label, 0.0) + float(c_val)

    items = [{"label": k, "contribution": round(v, 4)} for k, v in grouped.items() if abs(v) >= 0.005]
    pos = sorted([it for it in items if it["contribution"] > 0], key=lambda x: -x["contribution"])[:top_n]
    neg = sorted([it for it in items if it["contribution"] < 0], key=lambda x: x["contribution"])[:top_n]
    return {"positive": pos, "negative": neg}


def _compute_ml_breakdown(
    cfg: Settings,
    merged_record: dict[str, Any],
    bundle_loader: Any | None = None,
) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | None]:
    """Compute live ML predictions, signed drivers, probe comparison, and data-driven archetype."""
    row_df = pd.DataFrame([merged_record])
    plot_text = build_semantic_text(row_df.iloc[0])
    rec_text = build_reception_text(row_df.iloc[0])

    # Load embeddings from local cache if available; otherwise encode on the fly
    plot_emb: np.ndarray | None = None
    rec_emb: np.ndarray | None = None
    tid = _safe_int(merged_record.get("tmdb_id"))
    cur_mt = str(merged_record.get("media_type") or "movie")
    if tid is not None:
        stem_specs = [
            ("embeddings_ratings", "tmdb_enriched.parquet", None),
            ("embeddings_watchlist", "tmdb_watchlist.parquet", None),
            ("embeddings_movies", None, "movie"),
            ("embeddings_movie_gems", None, "movie"),
            ("embeddings_tv", None, "tv"),
            ("embeddings_tv_gems", None, "tv"),
        ]
        for stem, pq_name, fixed_mt in stem_specs:
            if fixed_mt is not None and fixed_mt != cur_mt:
                continue
            npy_p = cfg.data_dir / f"{stem}.npy"
            ids_p = cfg.data_dir / f"{stem}.ids.json"
            if not (npy_p.exists() and ids_p.exists()):
                continue
            ids_list = json.loads(ids_p.read_text(encoding="utf-8"))
            try:
                pos = ids_list.index(str(tid))
            except ValueError:
                continue
            if pq_name is not None and (cfg.data_dir / pq_name).exists():
                pq_mt = pd.read_parquet(cfg.data_dir / pq_name, columns=["media_type"])
                if pos < len(pq_mt) and str(pq_mt.iloc[pos]["media_type"] or "movie") != cur_mt:
                    continue
            arr = np.load(npy_p)
            if pos < len(arr):
                plot_emb = arr[pos : pos + 1].astype(np.float32)
                rec_npy = cfg.data_dir / f"{stem}_rec.npy"
                if rec_npy.exists():
                    rec_arr = np.load(rec_npy)
                    if pos < len(rec_arr):
                        rec_emb = rec_arr[pos : pos + 1].astype(np.float32)
                break

    st_model = None
    if plot_emb is None or rec_emb is None:
        try:
            st_model = _get_sentence_transformer(cfg.embedding_model)
            if plot_emb is None:
                plot_emb = np.asarray(
                    st_model.encode([plot_text], normalize_embeddings=True, show_progress_bar=False),
                    dtype=np.float32,
                )
            if rec_emb is None:
                rec_emb = np.asarray(
                    st_model.encode([rec_text], normalize_embeddings=True, show_progress_bar=False),
                    dtype=np.float32,
                )
        except Exception:
            pass

    probes_list: list[dict[str, Any]] = []
    probe_scores: np.ndarray | None = None
    if rec_emb is not None:
        try:
            probe_scores = compute_probe_scores(rec_emb, settings=cfg)
            labels_map = get_active_probe_labels(cfg)
            # Compare against user's elite (4.5★+) probe averages if available
            elite_avg: list[float] | None = None
            r_probes_p = cfg.data_dir / "embeddings_ratings_probes.npy"
            r_enr_p = cfg.data_dir / "tmdb_enriched.parquet"
            if r_probes_p.exists() and r_enr_p.exists():
                rp = np.load(r_probes_p)
                rdf = pd.read_parquet(r_enr_p)
                if len(rp) == len(rdf):
                    liked_col = rdf["is_liked"].fillna(False).astype(bool).to_numpy() if "is_liked" in rdf.columns else np.zeros(len(rdf), dtype=bool)
                    mask = (rdf["Rating"] >= cfg.elite_threshold).to_numpy() | liked_col
                    if mask.any():
                        elite_avg = [float(x) for x in rp[mask].mean(axis=0)]

            for j, key in enumerate(PROBE_COLS):
                val = float(probe_scores[0, j])
                base = elite_avg[j] if elite_avg and j < len(elite_avg) else None
                probes_list.append({
                    "key": key,
                    "label": labels_map.get(key, key),
                    "score": round(val, 4),
                    "elite_avg": round(base, 4) if base is not None else None,
                    "delta": round(val - base, 4) if base is not None else None,
                })
        except Exception:
            probe_scores = None

    models_out: dict[str, Any] = {}
    if plot_emb is not None:
        X_df = build_feature_matrix_df(
            row_df,
            plot_emb,
            reception_embeddings=rec_emb,
            probe_scores=probe_scores,
            settings=cfg,
        )
        for m_mode in ("standard", "datadriven"):
            paths = get_mode_paths(cfg, m_mode)
            reg_p, clf_p = Path(paths["reg_model"]), Path(paths["clf_model"])
            if not (reg_p.exists() and clf_p.exists()):
                continue
            try:
                bundle = bundle_loader(m_mode) if bundle_loader else None
                reg = bundle["reg"] if bundle else joblib.load(reg_p)
                clf = bundle["clf"] if bundle else joblib.load(clf_p)
                pred_r = float(np.clip(reg.predict(X_df)[0], 0.5, 5.0))
                p_el = float(np.clip(clf.predict_proba(X_df)[0, 1], 1e-4, 1.0 - 1e-4))
                labels = build_driver_labels(cfg, mode=m_mode)
                explained = _explain_single_prediction(reg, X_df, labels, top_n=5)
                entry: dict[str, Any] = {
                    "pred_rating": round(pred_r, 2),
                    "p_elite": round(p_el, 4),
                    "positive_drivers": explained["positive"],
                    "negative_drags": explained["negative"],
                }
                lin = reg.reg_a_ if hasattr(reg, "reg_a_") else reg
                prep = lin.named_steps.get("prep") if hasattr(lin, "named_steps") else None
                if prep and "taste_vec" in getattr(prep, "named_transformers_", {}):
                    tv = prep.named_transformers_["taste_vec"].named_steps["tv"]
                    emb_c = [c for c in X_df.columns if c.startswith("emb_")]
                    rec_c = [c for c in X_df.columns if c.startswith("rec_emb_")]
                    tv_vals = tv.transform(X_df[emb_c + rec_c])[0]
                    clust_idx = int(np.argmax(tv_vals[2:]))
                    cl_path = Path(paths["clusters"])
                    cl_label = f"Cluster {clust_idx + 1}"
                    if cl_path.exists():
                        cl_json = json.loads(cl_path.read_text(encoding="utf-8"))
                        cl_list = cl_json.get("clusters", [])
                        if clust_idx < len(cl_list):
                            cl_label = str(cl_list[clust_idx].get("label") or cl_label)
                    entry["plot_polarity"] = round(float(tv_vals[0]), 4)
                    entry["rec_polarity"] = round(float(tv_vals[1]), 4)
                    entry["top_cluster"] = cl_label
                models_out[m_mode] = entry
            except Exception:
                continue

    return {"models": models_out, "probes": probes_list}, plot_emb, rec_emb


def _compute_crew_history(
    cfg: Settings,
    merged_record: dict[str, Any],
    exclude_tmdb_id: int | None,
) -> list[dict[str, Any]]:
    """Find user's rated history for directors, writers, cinematographers, composers, and cast (O(1) indexed)."""
    idx = _build_local_index(cfg)
    crew_index: dict[tuple[str, str], list[dict[str, Any]]] = idx.get("crew_index", {})
    if not crew_index:
        return []
    role_specs = [
        ("Director", "directors"),
        ("Writer", "writers"),
        ("Cinematographer", "cinematographers"),
        ("Composer", "composers"),
        ("Cast", "top_cast"),
    ]
    targets: list[tuple[str, str, str]] = []
    seen_name_role: set[tuple[str, str]] = set()
    for label, col in role_specs:
        for person in _to_list(merged_record.get(col)):
            norm = person.strip().lower()
            if norm and (col, norm) not in seen_name_role:
                seen_name_role.add((col, norm))
                targets.append((label, col, person.strip()))

    if not targets:
        return []

    out: list[dict[str, Any]] = []
    for label, col, person in targets:
        raw_films = crew_index.get((col, person.lower()), [])
        films = [
            f for f in raw_films
            if exclude_tmdb_id is None or f.get("tmdb_id") != exclude_tmdb_id
        ]
        if films:
            films.sort(key=lambda f: (-(f["rating"] or 0.0), -(f["year"] or 0)))
            ratings_vals = [f["rating"] for f in films if f["rating"] is not None]
            out.append({
                "role": label,
                "name": person,
                "count": len(films),
                "avg_rating": round(float(np.mean(ratings_vals)), 2) if ratings_vals else None,
                "films": films[:8],
            })
    out.sort(key=lambda x: (-x["count"], -(x["avg_rating"] or 0.0)))
    return out[:10]


def _compute_related_rated(
    cfg: Settings,
    merged_record: dict[str, Any],
    plot_emb: np.ndarray | None,
) -> dict[str, Any]:
    """Find closest rated films (loved >= 4.0★ and lower-rated <= 3.0★) using 384D BAAI + 64D CF."""
    enr_path = cfg.data_dir / "tmdb_enriched.parquet"
    emb_path = cfg.data_dir / "embeddings_ratings.npy"
    if not enr_path.exists() or not emb_path.exists() or plot_emb is None:
        return {"loved": [], "disliked": []}

    r_df = pd.read_parquet(enr_path)
    r_emb = np.load(emb_path).astype(np.float32)
    if len(r_df) != len(r_emb) or len(r_df) == 0:
        return {"loved": [], "disliked": []}

    q = plot_emb[0].astype(np.float32)
    q_norm = float(np.linalg.norm(q))
    if q_norm > 1e-8:
        q = q / q_norm
    baai_sims = r_emb @ q

    # Optional MovieLens 64-D CF cosine similarity (movies only)
    cf_sims: np.ndarray | None = None
    tid = _safe_int(merged_record.get("tmdb_id"))
    imdb_id = str(merged_record.get("imdb_id") or "")
    cur_mt = str(merged_record.get("media_type") or "movie")
    cf_data = load_movielens_lookup(cfg) if cur_mt == "movie" else None
    if cf_data is not None:
        tmdb_map = cf_data["by_tmdb"]
        imdb_map = cf_data["by_imdb"]
        norm_factors = cf_data["norm_factors"]
        q_cf_idx = tmdb_map.get(tid) if tid is not None else None
        if q_cf_idx is None and imdb_id:
            q_cf_idx = imdb_map.get(imdb_id)
        if q_cf_idx is not None:
            q_vec = norm_factors[q_cf_idx]
            cf_sims = np.full(len(r_df), np.nan, dtype=np.float32)
            for i, row in enumerate(r_df.itertuples(index=False)):
                if str(getattr(row, "media_type", "movie") or "movie") != "movie":
                    continue
                rtid = getattr(row, "tmdb_id", None)
                riid = str(getattr(row, "imdb_id", "") or "")
                ridx = tmdb_map.get(int(rtid)) if pd.notna(rtid) else None
                if ridx is None and riid:
                    ridx = imdb_map.get(riid)
                if ridx is not None:
                    cf_sims[i] = float(np.dot(q_vec, norm_factors[ridx]))

    cur_genres = set(_to_list(merged_record.get("genres")))
    cur_dirs = set(_to_list(merged_record.get("directors")))

    loved: list[dict[str, Any]] = []
    disliked: list[dict[str, Any]] = []
    cur_mt = str(merged_record.get("media_type") or "movie")

    order = np.argsort(-baai_sims)
    for i in order:
        row = r_df.iloc[int(i)]
        rtid = _safe_int(row.get("tmdb_id"))
        rmt = str(row.get("media_type") or "movie")
        if tid is not None and rtid == tid and rmt == cur_mt:
            continue
        rating = _safe_float(row.get("Rating"))
        if rating is None:
            continue
        sim = float(baai_sims[int(i)])
        cf_val = float(cf_sims[int(i)]) if (cf_sims is not None and not np.isnan(cf_sims[int(i)])) else None
        row_genres = _to_list(row.get("genres"))
        row_dirs = _to_list(row.get("directors"))
        shared_g = [g for g in row_genres if g in cur_genres][:3]
        shared_d = [d for d in row_dirs if d in cur_dirs]

        item = {
            "tmdb_id": rtid,
            "media_type": rmt,
            "title": str(row.get("tmdb_title") or row.get("Name") or ""),
            "year": _safe_int(row.get("release_year") or row.get("Year")),
            "rating": rating,
            "is_liked": bool(row.get("is_liked", False)),
            "similarity": round(sim, 4),
            "cf_similarity": round(cf_val, 4) if cf_val is not None else None,
            "shared_genres": shared_g,
            "shared_directors": shared_d,
            "genres": row_genres[:3],
        }
        if rating >= 4.0 and len(loved) < 6:
            loved.append(item)
        elif rating <= 3.0 and sim >= 0.45 and len(disliked) < 4:
            disliked.append(item)
        if len(loved) >= 6 and len(disliked) >= 4:
            break

    return {"loved": loved, "disliked": disliked}


def _compute_similar_unseen(
    cfg: Settings,
    merged_record: dict[str, Any],
    plot_emb: np.ndarray | None,
    model_mode: str = "standard",
) -> dict[str, list[dict[str, Any]]]:
    """Recommend similar unseen titles in the same category (top taste matches + hidden gems)."""
    if plot_emb is None:
        return {"best_matches": [], "hidden_gems": []}

    q = plot_emb[0].astype(np.float32)
    qn = float(np.linalg.norm(q))
    if qn > 1e-8:
        q = q / qn

    dismissed = hidden_ids(cfg)
    rated_uris, rated_titles = get_user_rated_keys(cfg)
    wl_items = get_user_watchlist_items(cfg)
    wl_keys = {(str(it.get("media_type", "movie")), int(it["tmdb_id"])) for it in wl_items if it.get("tmdb_id") is not None}

    cur_tid = _safe_int(merged_record.get("tmdb_id"))
    cur_mt = str(merged_record.get("media_type") or "movie")
    cur_genres = set(_to_list(merged_record.get("genres")))

    rec_dir = Path(get_mode_paths(cfg, model_mode)["rec_dir"])
    # Load pre-scored CSV lookup for pred_rating & composite_score
    scored_lookup: dict[tuple[str, int], dict[str, Any]] = {}
    csv_specs = [
        ("movie_recommendations.csv", "movie"),
        ("movie_hidden_gems.csv", "movie"),
        ("series_recommendations.csv", "tv"),
        ("series_hidden_gems.csv", "tv"),
        ("watchlist_ranked.csv", "movie"),
    ]
    for fname, def_mt in csv_specs:
        p = rec_dir / fname
        if not p.exists():
            continue
        df_csv = pd.read_csv(p)
        for row in df_csv.to_dict(orient="records"):
            tid = _safe_int(row.get("tmdb_id"))
            if tid is None:
                continue
            mt = str(row.get("media_type") or def_mt)
            scored_lookup.setdefault((mt, tid), row)

    idx = _build_local_index(cfg)
    rated_keys = set(idx["rated_map"].keys())

    # Prefer same media type first, then cross-media if needed
    pool_specs = (
        [
            ("embeddings_movies", "tmdb_movie_candidates.parquet", "movie", False),
            ("embeddings_movie_gems", "tmdb_movie_gems.parquet", "movie", True),
            ("embeddings_watchlist", "tmdb_watchlist.parquet", "movie", False),
        ]
        if cur_mt == "movie"
        else [
            ("embeddings_tv", "tmdb_tv_candidates.parquet", "tv", False),
            ("embeddings_tv_gems", "tmdb_tv_gems.parquet", "tv", True),
            ("embeddings_watchlist", "tmdb_watchlist.parquet", "tv", False),
        ]
    )

    seen_keys: set[tuple[str, int]] = set()
    best_candidates: list[dict[str, Any]] = []
    gem_candidates: list[dict[str, Any]] = []

    for emb_stem, pq_name, def_mt, is_gem_pool in pool_specs:
        emb_p = cfg.data_dir / f"{emb_stem}.npy"
        ids_p = cfg.data_dir / f"{emb_stem}.ids.json"
        pq_p = cfg.data_dir / pq_name
        if not (emb_p.exists() and ids_p.exists() and pq_p.exists()):
            continue
        emb = np.load(emb_p).astype(np.float32)
        ids = json.loads(ids_p.read_text(encoding="utf-8"))
        df = pd.read_parquet(pq_p)
        if len(emb) != len(ids) or "tmdb_id" not in df.columns:
            continue
        df_dedup = df.drop_duplicates(subset=["tmdb_id"], keep="first").set_index("tmdb_id")
        sims = emb @ q

        for i, raw_id in enumerate(ids):
            tid = _safe_int(raw_id)
            if tid is None or tid not in df_dedup.index:
                continue
            row = df_dedup.loc[tid]
            mt = str(row.get("media_type") or def_mt)
            if cur_mt == "tv" and mt != "tv":
                continue
            key = (mt, tid)
            if cur_tid is not None and key == (cur_mt, cur_tid):
                continue
            if key in seen_keys or key in dismissed or key in rated_keys:
                continue
            if f"tmdb:{mt}:{tid}" in rated_uris:
                continue
            title = str(row.get("tmdb_title") or row.get("Name") or "")
            if normalize_title(title) in rated_titles:
                continue
            seen_keys.add(key)

            row_genres = _to_list(row.get("genres"))
            shared_g = [g for g in row_genres if g in cur_genres]
            if cur_genres and not shared_g and float(sims[i]) < 0.68:
                continue

            sc = scored_lookup.get(key, {})
            pred_r = _safe_float(sc.get("pred_rating"))
            p_el = _safe_float(sc.get("p_elite"))
            vc = _safe_int(row.get("vote_count")) or 0
            va = _safe_float(row.get("vote_average"))
            imdb_r = _safe_float(row.get("imdb_rating"))
            sim = float(sims[i])
            genre_bonus = 0.08 if shared_g else 0.0
            ml_norm = ((pred_r - 2.5) / 2.5) if pred_r is not None else (((va or 6.5) - 5.0) / 5.0)
            rank_score = 0.62 * sim + 0.38 * np.clip(ml_norm, 0.0, 1.0) + genre_bonus

            item = {
                "tmdb_id": tid,
                "media_type": mt,
                "title": title,
                "year": _safe_int(row.get("release_year") or row.get("Year")),
                "genres": row_genres[:3],
                "shared_genres": shared_g[:3],
                "directors": _to_list(row.get("directors"))[:2],
                "vote_average": va,
                "vote_count": vc,
                "imdb_rating": imdb_r,
                "pred_rating": round(pred_r, 2) if pred_r is not None else None,
                "p_elite": round(p_el, 4) if p_el is not None else None,
                "top_drivers": str(sc.get("top_drivers") or ""),
                "similarity": round(sim, 4),
                "in_watchlist": key in wl_keys or (emb_stem == "embeddings_watchlist"),
                "_rank": float(rank_score),
            }
            best_candidates.append(item)
            if is_gem_pool or (0 < vc <= 2000):
                gem_candidates.append(item)

    best_candidates.sort(key=lambda x: -x["_rank"])
    gem_candidates.sort(key=lambda x: -x["_rank"])

    def _strip(items: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
        res = []
        for it in items[:limit]:
            copy = dict(it)
            copy.pop("_rank", None)
            res.append(copy)
        return res

    return {
        "best_matches": _strip(best_candidates, 8),
        "hidden_gems": _strip(gem_candidates, 6),
    }


def get_title_detail(
    cfg: Settings,
    media_type: str,
    tmdb_id: int,
    model_mode: str = "standard",
    bundle_loader: Any | None = None,
) -> dict[str, Any]:
    """Assemble full rich detail payload for a movie or TV series."""
    idx = _build_local_index(cfg)
    key = (media_type, int(tmdb_id))
    local = dict(idx["by_key"].get(key, {}))
    extended = fetch_extended_tmdb_details(cfg, media_type, int(tmdb_id)) or {}

    merged = dict(local)
    for k, v in extended.items():
        if v is not None and v != "" and v != []:
            merged[k] = v
    merged["tmdb_id"] = int(tmdb_id)
    merged["media_type"] = media_type

    title = str(merged.get("tmdb_title") or merged.get("Name") or f"TMDB {tmdb_id}")
    year = _safe_int(merged.get("release_year") or merged.get("Year"))
    imdb_id = str(merged.get("imdb_id") or "").strip()

    # Merge external ratings / reception from caches (fetching missing IMDb/OMDb/Wikipedia in parallel)
    if imdb_id.startswith("tt"):
        need_imdb = merged.get("imdb_rating") is None and (
            (cfg.data_dir / "imdb_ratings.parquet").exists() or bool(cfg.tmdb_api_key)
        )
        omdb_rec = idx["omdb_cache"].get(imdb_id)
        need_omdb = omdb_rec is None and bool(cfg.omdb_api_key)
        wiki_rec = idx["wiki_cache"].get(imdb_id)
        need_wiki = wiki_rec is None and bool(cfg.tmdb_api_key)

        if need_imdb or need_omdb or need_wiki:
            def _fetch_imdb() -> tuple[float | None, int | None]:
                try:
                    imdb_df = ensure_imdb_ratings(cfg)
                    hit = imdb_df[imdb_df["imdb_id"] == imdb_id]
                    if not hit.empty:
                        return _safe_float(hit.iloc[0]["imdb_rating"]), _safe_int(hit.iloc[0]["imdb_votes"])
                except Exception:
                    pass
                return None, None

            def _fetch_omdb() -> dict[str, Any] | None:
                try:
                    omdb_map = fetch_omdb_batch([imdb_id], settings=cfg, max_new_requests=1, max_workers=1)
                    return omdb_map.get(imdb_id)
                except Exception:
                    return None

            def _fetch_wiki() -> dict[str, Any] | None:
                try:
                    wiki_map = fetch_wikipedia_reception_batch([imdb_id], settings=cfg, max_workers=1, max_new_requests=1)
                    return wiki_map.get(imdb_id)
                except Exception:
                    return None

            with ThreadPoolExecutor(max_workers=3) as pool:
                fut_imdb = pool.submit(_fetch_imdb) if need_imdb else None
                fut_omdb = pool.submit(_fetch_omdb) if need_omdb else None
                fut_wiki = pool.submit(_fetch_wiki) if need_wiki else None

                if fut_imdb is not None:
                    ir, iv = fut_imdb.result()
                    if ir is not None:
                        merged["imdb_rating"] = ir
                        merged["imdb_votes"] = iv
                if fut_omdb is not None:
                    omdb_rec = fut_omdb.result()
                    if omdb_rec:
                        idx["omdb_cache"][imdb_id] = omdb_rec
                if fut_wiki is not None:
                    wiki_rec = fut_wiki.result()
                    if wiki_rec:
                        idx["wiki_cache"][imdb_id] = wiki_rec

        if omdb_rec and omdb_rec.get("status") == "ok":
            for fld in ("rt_tomatometer", "metacritic_score", "awards_text", "oscar_wins", "oscar_noms", "award_wins", "award_noms"):
                if merged.get(fld) in (None, "", 0) and omdb_rec.get(fld) not in (None, ""):
                    merged[fld] = omdb_rec[fld]
            if merged.get("imdb_rating") is None and omdb_rec.get("omdb_imdb_rating") is not None:
                merged["imdb_rating"] = omdb_rec["omdb_imdb_rating"]

        if wiki_rec:
            if not merged.get("reception_text") and wiki_rec.get("reception_text"):
                merged["reception_text"] = wiki_rec["reception_text"]
            if merged.get("rt_tomatometer") is None and wiki_rec.get("wiki_rt_score") is not None:
                merged["rt_tomatometer"] = wiki_rec["wiki_rt_score"]
            if merged.get("metacritic_score") is None and wiki_rec.get("wiki_mc_score") is not None:
                merged["metacritic_score"] = wiki_rec["wiki_mc_score"]

    # User status (rated, watchlist, dismissed, personal review)
    rated_info = idx["rated_map"].get(key)
    wl_info = idx["wl_map"].get(key)
    dismissed = hidden_ids(cfg)
    lb_uri = str(
        (rated_info or {}).get("Letterboxd URI")
        or (wl_info or {}).get("Letterboxd URI")
        or merged.get("Letterboxd URI")
        or merged.get("letterboxd_uri")
        or ""
    ).strip()

    user_review = None
    if lb_uri and lb_uri in idx["rev_by_uri"]:
        user_review = idx["rev_by_uri"][lb_uri]
    else:
        norm_t = normalize_title(title)
        user_review = idx["rev_by_title"].get((norm_t, year)) or idx["rev_by_title"].get((norm_t, None))
        if user_review and not lb_uri.startswith("http") and user_review.get("letterboxd_uri"):
            lb_uri = user_review["letterboxd_uri"]

    # ML breakdown, crew history, related rated movies, similar unseen recommendations
    ml_info, plot_emb, _ = _compute_ml_breakdown(cfg, merged, bundle_loader=bundle_loader)
    crew_history = _compute_crew_history(cfg, merged, exclude_tmdb_id=int(tmdb_id))
    related_rated = _compute_related_rated(cfg, merged, plot_emb=plot_emb)
    similar_unseen = _compute_similar_unseen(cfg, merged, plot_emb=plot_emb, model_mode=model_mode)

    # Annotate TMDB recommendations with user status
    rated_uris, rated_titles = get_user_rated_keys(cfg)
    tmdb_recs_annotated = []
    for tr in extended.get("tmdb_recommendations") or []:
        tkey = (tr["media_type"], int(tr["tmdb_id"]))
        is_r = (tkey in idx["rated_map"]) or (f"tmdb:{tkey[0]}:{tkey[1]}" in rated_uris) or (normalize_title(tr["title"]) in rated_titles)
        tmdb_recs_annotated.append({
            **tr,
            "is_rated": is_r,
            "user_rating": idx["rated_map"].get(tkey, {}).get("Rating"),
            "in_watchlist": tkey in idx["wl_map"],
        })

    poster_path = str(merged.get("poster_path") or "")
    backdrop_path = str(merged.get("backdrop_path") or "")
    links = _get_cached_links_only(
        cfg,
        tmdb_id=int(tmdb_id),
        media_type=media_type,
        imdb_id=imdb_id,
        title=title,
        letterboxd_uri=lb_uri if lb_uri.startswith("http") else "",
    )

    return _clean_json_val({
        "tmdb_id": int(tmdb_id),
        "media_type": media_type,
        "imdb_id": imdb_id,
        "title": title,
        "original_title": str(merged.get("original_title") or ""),
        "release_date": str(merged.get("release_date") or ""),
        "year": year,
        "runtime_min": _safe_float(merged.get("runtime_min")),
        "number_of_seasons": _safe_int(merged.get("number_of_seasons")),
        "number_of_episodes": _safe_int(merged.get("number_of_episodes")),
        "status": str(merged.get("status") or ""),
        "tagline": str(merged.get("tagline") or ""),
        "overview": str(merged.get("overview") or ""),
        "genres": _to_list(merged.get("genres")),
        "keywords": _to_list(merged.get("keywords"))[:20],
        "original_language": str(merged.get("original_language") or ""),
        "production_countries": _to_list(merged.get("production_countries")),
        "production_companies": _to_list(merged.get("production_companies")),
        "budget": _safe_int(merged.get("budget")),
        "revenue": _safe_int(merged.get("revenue")),
        "poster_url": f"https://image.tmdb.org/t/p/w342{poster_path}" if poster_path else "",
        "backdrop_url": f"https://image.tmdb.org/t/p/w1280{backdrop_path}" if backdrop_path else "",
        "ratings": {
            "vote_average": _safe_float(merged.get("vote_average")),
            "vote_count": _safe_int(merged.get("vote_count")),
            "imdb_rating": _safe_float(merged.get("imdb_rating")),
            "imdb_votes": _safe_int(merged.get("imdb_votes")),
            "rt_tomatometer": _safe_float(merged.get("rt_tomatometer")),
            "metacritic_score": _safe_float(merged.get("metacritic_score")),
            "awards_text": str(merged.get("awards_text") or ""),
        },
        "links": links,
        "user_status": {
            "is_rated": rated_info is not None,
            "user_rating": _safe_float((rated_info or {}).get("Rating")),
            "is_liked": bool((rated_info or {}).get("is_liked", False)),
            "rated_date": str((rated_info or {}).get("Date") or "")[:10],
            "in_watchlist": wl_info is not None,
            "is_dismissed": key in dismissed,
            "letterboxd_uri": lb_uri,
            "user_review": user_review,
        },
        "credits": {
            "directors": _to_list(merged.get("directors")),
            "writers": _to_list(merged.get("writers")),
            "cinematographers": _to_list(merged.get("cinematographers")),
            "composers": _to_list(merged.get("composers")),
            "editors": _to_list(merged.get("editors")),
            "cast": extended.get("cast_detailed") or [{"name": n, "character": "", "profile_url": ""} for n in _to_list(merged.get("top_cast"))],
        },
        "reviews": {
            "user_review": user_review,
            "wikipedia_reception": str(merged.get("reception_text") or ""),
            "tmdb_reviews": extended.get("tmdb_reviews_list") or (
                [{"author": "TMDB Reviewer", "rating": None, "created_at": "", "content": s, "url": ""} for s in str(merged.get("tmdb_reviews") or "").split(" | ") if s.strip()]
            ),
        },
        "videos": extended.get("videos") or [],
        "watch_providers": extended.get("watch_providers") or {"countries": {}, "available_countries": []},
        "ml": ml_info,
        "crew_history": crew_history,
        "related_rated": related_rated,
        "similar_unseen": {
            **similar_unseen,
            "tmdb_similar": tmdb_recs_annotated,
        },
    })


def get_title_trailer(cfg: Settings, media_type: str, tmdb_id: int) -> dict[str, Any]:
    """Fetch ranked YouTube trailer/video options for inline playback."""
    idx = _build_local_index(cfg)
    local = idx["by_key"].get((media_type, int(tmdb_id)), {})
    title = str(local.get("tmdb_title") or local.get("Name") or "")
    year = _safe_int(local.get("release_year") or local.get("Year"))

    extended = fetch_extended_tmdb_details(cfg, media_type, int(tmdb_id))
    videos = (extended or {}).get("videos") or []
    if extended and not title:
        title = str(extended.get("tmdb_title") or "")
        year = _safe_int(extended.get("release_year"))

    search_q = f"{title} {year or ''} official trailer".strip()
    return {
        "tmdb_id": int(tmdb_id),
        "media_type": media_type,
        "title": title,
        "year": year,
        "videos": videos,
        "youtube_search_url": f"https://www.youtube.com/results?search_query={quote(search_q)}",
    }


def get_rated_library(cfg: Settings) -> dict[str, Any]:
    """Return user's full rated film library + personal filmmaker & genre stats."""
    idx = _build_local_index(cfg)
    rated_items = list(idx["rated_map"].values())
    if not rated_items:
        return {"items": [], "stats": {}}

    items_out: list[dict[str, Any]] = []
    dir_stats: dict[str, list[float]] = {}
    dop_stats: dict[str, list[float]] = {}
    comp_stats: dict[str, list[float]] = {}
    genre_stats: dict[str, list[float]] = {}
    decade_stats: dict[str, list[float]] = {}

    for r in rated_items:
        rating = _safe_float(r.get("Rating"))
        yr = _safe_int(r.get("release_year") or r.get("Year"))
        mt = str(r.get("media_type") or "movie")
        tid = _safe_int(r.get("tmdb_id"))
        title = str(r.get("tmdb_title") or r.get("Name") or "")
        genres = _to_list(r.get("genres"))
        dirs = _to_list(r.get("directors"))
        dops = _to_list(r.get("cinematographers"))
        comps = _to_list(r.get("composers"))
        lb = str(r.get("Letterboxd URI") or r.get("letterboxd_uri") or "")

        if rating is not None:
            for d in dirs:
                dir_stats.setdefault(d, []).append(rating)
            for p in dops:
                dop_stats.setdefault(p, []).append(rating)
            for c in comps:
                comp_stats.setdefault(c, []).append(rating)
            for g in genres:
                genre_stats.setdefault(g, []).append(rating)
            if yr:
                dec = f"{(yr // 10) * 10}s"
                decade_stats.setdefault(dec, []).append(rating)

        poster_path = str(r.get("poster_path") or "")
        items_out.append({
            "tmdb_id": tid,
            "media_type": mt,
            "title": title,
            "year": yr,
            "rating": rating,
            "is_liked": bool(r.get("is_liked", False)),
            "date": str(r.get("Date") or "")[:10],
            "runtime_min": _safe_float(r.get("runtime_min")),
            "imdb_id": str(r.get("imdb_id") or ""),
            "imdb_rating": _safe_float(r.get("imdb_rating")),
            "rt_tomatometer": _safe_float(r.get("rt_tomatometer")),
            "metacritic_score": _safe_float(r.get("metacritic_score")),
            "vote_average": _safe_float(r.get("vote_average")),
            "original_language": str(r.get("original_language") or ""),
            "genres": genres,
            "directors": dirs,
            "cinematographers": dops,
            "composers": comps,
            "poster_url": f"https://image.tmdb.org/t/p/w185{poster_path}" if poster_path else "",
            "letterboxd_uri": lb if lb.startswith("http") else "",
        })

    items_out.sort(key=lambda x: (x.get("date") or "", x.get("rating") or 0.0), reverse=True)

    def _top_buckets(d: dict[str, list[float]], min_count: int = 2, limit: int = 8) -> list[dict[str, Any]]:
        rows = []
        for name, vals in d.items():
            if len(vals) < min_count:
                continue
            avg = float(np.mean(vals))
            # Mild Bayesian smoothing toward 3.6 so 5-film 4.5★ beats 2-film 4.5★
            bayes = (sum(vals) + 2.0 * 3.6) / (len(vals) + 2.0)
            rows.append({"name": name, "count": len(vals), "avg_rating": round(avg, 2), "_score": bayes})
        rows.sort(key=lambda x: (-x["_score"], -x["count"]))
        return [{k: v for k, v in r.items() if k != "_score"} for r in rows[:limit]]

    all_ratings = [it["rating"] for it in items_out if it["rating"] is not None]
    stats = {
        "total": len(items_out),
        "avg_rating": round(float(np.mean(all_ratings)), 2) if all_ratings else None,
        "elite_count": sum(1 for it in items_out if (it["rating"] or 0) >= cfg.elite_threshold or it["is_liked"]),
        "liked_count": sum(1 for it in items_out if it["is_liked"]),
        "top_directors": _top_buckets(dir_stats, min_count=3, limit=8),
        "top_cinematographers": _top_buckets(dop_stats, min_count=3, limit=6),
        "top_composers": _top_buckets(comp_stats, min_count=3, limit=6),
        "top_genres": _top_buckets(genre_stats, min_count=5, limit=10),
        "by_decade": sorted(
            [{"decade": k, "count": len(v), "avg_rating": round(float(np.mean(v)), 2)} for k, v in decade_stats.items()],
            key=lambda x: x["decade"],
        ),
    }
    return _clean_json_val({"items": items_out, "stats": stats})


def rank_by_mood(
    cfg: Settings,
    mood: str,
    items: list[dict[str, Any]],
) -> dict[str, float]:
    """Compute BAAI semantic cosine similarity between a mood query and candidate items."""
    query = mood.strip()
    if not query or not items:
        return {}

    st = _get_sentence_transformer(cfg.embedding_model)
    q_vec = np.asarray(
        st.encode([query], normalize_embeddings=True, show_progress_bar=False)[0],
        dtype=np.float32,
    )

    # Load all cached embedding tables once into a lookup map
    emb_lookup: dict[tuple[str, int], np.ndarray] = {}
    stems = [
        ("embeddings_watchlist", "tmdb_watchlist.parquet", "movie"),
        ("embeddings_movies", None, "movie"),
        ("embeddings_movie_gems", None, "movie"),
        ("embeddings_tv", None, "tv"),
        ("embeddings_tv_gems", None, "tv"),
        ("embeddings_ratings", "tmdb_enriched.parquet", "movie"),
    ]
    for stem, pq_name, def_mt in stems:
        npy_p = cfg.data_dir / f"{stem}.npy"
        ids_p = cfg.data_dir / f"{stem}.ids.json"
        if not (npy_p.exists() and ids_p.exists()):
            continue
        arr = np.load(npy_p).astype(np.float32)
        ids = json.loads(ids_p.read_text(encoding="utf-8"))
        if len(arr) != len(ids):
            continue
        mt_list: list[str] | None = None
        if pq_name and (cfg.data_dir / pq_name).exists():
            pq_df = pd.read_parquet(cfg.data_dir / pq_name, columns=["media_type"])
            if len(pq_df) == len(ids):
                mt_list = [str(m or def_mt) for m in pq_df["media_type"].tolist()]
        for pos, raw_id in enumerate(ids):
            tid = _safe_int(raw_id)
            mt_val = mt_list[pos] if mt_list else def_mt
            if tid is not None and (mt_val, tid) not in emb_lookup:
                emb_lookup[(mt_val, tid)] = arr[pos]

    idx = _build_local_index(cfg)
    scores: dict[str, float] = {}
    missing_keys: list[str] = []
    missing_texts: list[str] = []

    for it in items:
        tid = _safe_int(it.get("tmdb_id"))
        mt = str(it.get("media_type") or "movie")
        if tid is None:
            continue
        key_str = f"{mt}:{tid}"
        vec = emb_lookup.get((mt, tid))
        if vec is not None and vec.shape[0] == q_vec.shape[0]:
            scores[key_str] = round(float(np.dot(vec, q_vec)), 4)
        else:
            rec = idx["by_key"].get((mt, tid), it)
            text = build_semantic_text(pd.Series(rec))
            missing_keys.append(key_str)
            missing_texts.append(text)

    if missing_texts:
        vecs = np.asarray(
            st.encode(missing_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )
        dots = vecs @ q_vec
        for k_str, val in zip(missing_keys, dots):
            scores[k_str] = round(float(val), 4)

    return scores
