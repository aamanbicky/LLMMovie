"""External enrichment: IMDb official dataset, OMDb (RT/Metacritic/Awards), and Wikipedia reception."""

from __future__ import annotations

import gzip
import io
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import Settings, get_settings

IMDB_RATINGS_URL = "https://datasets.imdbws.com/title.ratings.tsv.gz"
WIKIDATA_SPARQL_URL = "https://query.wikidata.org/sparql"
WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
OMDB_API_URL = "https://www.omdbapi.com/"

_USER_AGENT = "LetterboxdML/1.0 (personal taste recommender; local research)"

_OSCAR_WON_RE = re.compile(r"Won\s+(\d+)\s+Oscar", re.IGNORECASE)
_OSCAR_NOM_RE = re.compile(r"Nominated for\s+(\d+)\s+Oscar", re.IGNORECASE)
_WINS_RE = re.compile(r"(\d+)\s+win", re.IGNORECASE)
_NOMS_RE = re.compile(r"(\d+)\s+nomination", re.IGNORECASE)

_RT_SCORE_RE = re.compile(
    r"Rotten Tomatoes[^.\n]{0,160}?(\d{1,3})%",
    re.IGNORECASE,
)
_RT_PCT_FIRST_RE = re.compile(
    r"(\d{1,3})%\s+(?:approval\s+)?(?:rating\s+)?on\s+Rotten Tomatoes",
    re.IGNORECASE,
)
_MC_SCORE_RE = re.compile(
    r"Metacritic[^.\n]{0,160}?(?:score of|average of|assigned[^.\n]{0,40}?)\s+(\d{1,3})(?:\s*(?:out of 100|/100))?",
    re.IGNORECASE,
)


def parse_omdb_awards(awards_text: str | None) -> tuple[int, int, int, int]:
    """Parse OMDb Awards string into (oscar_wins, oscar_noms, award_wins, award_noms)."""
    if not awards_text or str(awards_text).strip().upper() == "N/A":
        return 0, 0, 0, 0
    txt = str(awards_text)
    ow = sum(int(m) for m in _OSCAR_WON_RE.findall(txt))
    on = sum(int(m) for m in _OSCAR_NOM_RE.findall(txt))
    wins = sum(int(m) for m in _WINS_RE.findall(txt))
    noms = sum(int(m) for m in _NOMS_RE.findall(txt))
    return ow, on, wins, noms


def extract_scores_from_text(text: str | None) -> tuple[float | None, float | None]:
    """Extract (rt_tomatometer, metacritic_score) from Wikipedia critical reception prose."""
    if not text:
        return None, None
    rt_val: float | None = None
    mc_val: float | None = None

    m_rt = _RT_SCORE_RE.search(text) or _RT_PCT_FIRST_RE.search(text)
    if m_rt:
        score = int(m_rt.group(1))
        if 0 <= score <= 100:
            rt_val = float(score)

    m_mc = _MC_SCORE_RE.search(text)
    if m_mc:
        score = int(m_mc.group(1))
        if 0 <= score <= 100:
            mc_val = float(score)

    return rt_val, mc_val


def extract_reception_section(full_text: str | None, max_chars: int = 1800) -> str:
    """Slice critical reception / response prose from a plain-text Wikipedia article."""
    if not full_text:
        return ""
    # Prefer specific Critical response / reception subsection over Box office
    sub_match = re.search(
        r"===\s*(Critical response|Critical reception|Reviews)\s*===\s*(.*?)(?=\n==[^=]|\n===\s*(?:Accolades|Awards|Box office|Home media|Legacy|Themes|See also)\s*===|\Z)",
        full_text,
        re.IGNORECASE | re.DOTALL,
    )
    if sub_match:
        snippet = " ".join(sub_match.group(2).split())
        if len(snippet) >= 80:
            return snippet[:max_chars]

    sec_match = re.search(
        r"==\s*(Reception|Critical reception|Critical response)\s*==\s*(.*?)(?=\n==\s*[A-Za-z]|\Z)",
        full_text,
        re.IGNORECASE | re.DOTALL,
    )
    if sec_match:
        body = sec_match.group(2)
        # Drop === Box office === subsection if it precedes reviews
        body = re.sub(
            r"===\s*Box office\s*===.*?(?=\n===|\Z)",
            " ",
            body,
            flags=re.IGNORECASE | re.DOTALL,
        )
        body = re.sub(r"===+\s*[^=]+\s*===+", " ", body)
        snippet = " ".join(body.split())
        if len(snippet) >= 60:
            return snippet[:max_chars]

    return ""


def _parse_num_from_omdb(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.upper() == "N/A":
        return None
    s = s.replace(",", "").rstrip("%")
    if "/" in s:
        s = s.split("/", 1)[0]
    try:
        return float(s)
    except ValueError:
        return None


def _load_jsonl_cache(path: Path, key_col: str = "imdb_id") -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = str(rec.get(key_col) or "").strip()
            if key:
                cache[key] = rec
    return cache


def ensure_imdb_ratings(
    settings: Settings | None = None,
    force: bool = False,
    max_age_days: int = 7,
) -> pd.DataFrame:
    """Download and cache IMDb official title.ratings.tsv.gz into parquet."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()
    out_path = cfg.data_dir / "imdb_ratings.parquet"

    if not force and out_path.exists():
        mtime = datetime.fromtimestamp(out_path.stat().st_mtime, tz=timezone.utc)
        if datetime.now(timezone.utc) - mtime < timedelta(days=max_age_days):
            return pd.read_parquet(out_path)

    resp = requests.get(IMDB_RATINGS_URL, headers={"User-Agent": _USER_AGENT}, timeout=60)
    resp.raise_for_status()
    with gzip.GzipFile(fileobj=io.BytesIO(resp.content)) as gz:
        df = pd.read_csv(
            gz,
            sep="\t",
            dtype={"tconst": "string", "averageRating": "float32", "numVotes": "int32"},
        )
    df = df.rename(
        columns={
            "tconst": "imdb_id",
            "averageRating": "imdb_rating",
            "numVotes": "imdb_votes",
        }
    )
    df.to_parquet(out_path, index=False)
    return df


@retry(
    retry=retry_if_exception_type((requests.ConnectionError, requests.Timeout)),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=8),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _omdb_get(session: requests.Session, imdb_id: str, api_key: str) -> dict[str, Any]:
    resp = session.get(
        OMDB_API_URL,
        params={"i": imdb_id, "apikey": api_key},
        timeout=15,
    )
    if resp.status_code in {401, 429}:
        return {"Response": "False", "Error": f"HTTP {resp.status_code}: Request limit reached"}
    resp.raise_for_status()
    return resp.json()


def fetch_omdb_batch(
    imdb_ids: list[str],
    settings: Settings | None = None,
    max_new_requests: int = 900,
    max_workers: int = 6,
) -> dict[str, dict[str, Any]]:
    """Fetch OMDb Rotten Tomatoes, Metacritic, and Awards for imdb_ids with resumable cache."""
    cfg = settings or get_settings()
    cache_path = cfg.data_dir / "omdb_cache.jsonl"
    cache = _load_jsonl_cache(cache_path, key_col="imdb_id")

    if not cfg.omdb_api_key or max_new_requests <= 0:
        return cache

    seen_order: list[str] = []
    seen_set: set[str] = set()
    for iid in imdb_ids:
        s = str(iid or "").strip()
        if s.startswith("tt") and s not in cache and s not in seen_set:
            seen_set.add(s)
            seen_order.append(s)
    pending = seen_order[:max_new_requests]
    if not pending:
        return cache

    session = requests.Session()
    stop_event = threading.Event()
    write_lock = threading.Lock()

    def _worker(iid: str) -> dict[str, Any] | None:
        if stop_event.is_set():
            return None
        try:
            data = _omdb_get(session, iid, cfg.omdb_api_key)
        except Exception:
            return None

        if data.get("Response") == "False":
            err = str(data.get("Error") or "")
            if "limit" in err.lower() or "invalid api key" in err.lower():
                stop_event.set()
                return None
            return {"imdb_id": iid, "status": "not_found", "error": err}

        rt_score: float | None = None
        mc_score = _parse_num_from_omdb(data.get("Metascore"))
        for rating_obj in data.get("Ratings") or []:
            src = str(rating_obj.get("Source") or "")
            val = rating_obj.get("Value")
            if "Rotten Tomatoes" in src:
                rt_score = _parse_num_from_omdb(val)
            elif "Metacritic" in src and mc_score is None:
                mc_score = _parse_num_from_omdb(val)

        awards_txt = str(data.get("Awards") or "")
        if awards_txt.upper() == "N/A":
            awards_txt = ""
        ow, on, wins, noms = parse_omdb_awards(awards_txt)

        return {
            "imdb_id": iid,
            "status": "ok",
            "omdb_imdb_rating": _parse_num_from_omdb(data.get("imdbRating")),
            "omdb_imdb_votes": _parse_num_from_omdb(data.get("imdbVotes")),
            "rt_tomatometer": rt_score,
            "metacritic_score": mc_score,
            "awards_text": awards_txt,
            "oscar_wins": ow,
            "oscar_noms": on,
            "award_wins": wins,
            "award_noms": noms,
        }

    with cache_path.open("a", encoding="utf-8") as fh:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_worker, iid) for iid in pending]
            for fut in as_completed(futures):
                rec = fut.result()
                if rec is None:
                    continue
                with write_lock:
                    cache[rec["imdb_id"]] = rec
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
    return cache


def _resolve_wikipedia_titles_wikidata(
    imdb_ids: list[str],
    session: requests.Session,
) -> dict[str, str]:
    """Resolve IMDb IDs -> English Wikipedia titles via Wikidata SPARQL in batches."""
    mapping: dict[str, str] = {}
    batch_size = 75
    for i in range(0, len(imdb_ids), batch_size):
        chunk = imdb_ids[i : i + batch_size]
        values_clause = " ".join(f'"{iid}"' for iid in chunk)
        query = (
            "SELECT ?imdb ?title WHERE { "
            f"VALUES ?imdb {{ {values_clause} }} "
            "?item wdt:P345 ?imdb . "
            "?art schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?title . "
            "}"
        )
        try:
            resp = session.get(
                WIKIDATA_SPARQL_URL,
                params={"query": query, "format": "json"},
                headers={"User-Agent": _USER_AGENT},
                timeout=25,
            )
            if resp.status_code == 200:
                bindings = resp.json().get("results", {}).get("bindings", [])
                for row in bindings:
                    iid = row.get("imdb", {}).get("value")
                    title = row.get("title", {}).get("value")
                    if iid and title and iid not in mapping:
                        mapping[iid] = title
        except Exception:
            pass
        time.sleep(0.1)
    return mapping


def _fetch_wiki_extract(
    thread_local: threading.local,
    title: str,
) -> tuple[bool, str]:
    """Fetch plain-text Wikipedia extract with thread-local Session and 429 backoff."""
    sess = getattr(thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        thread_local.session = sess

    for attempt in range(4):
        try:
            resp = sess.get(
                WIKIPEDIA_API_URL,
                params={
                    "action": "query",
                    "prop": "extracts",
                    "explaintext": 1,
                    "redirects": 1,
                    "titles": title,
                    "format": "json",
                },
                headers={"User-Agent": _USER_AGENT},
                timeout=20,
            )
            if resp.status_code in {429, 502, 503, 504}:
                retry_after = float(resp.headers.get("Retry-After", 1.5 * (2**attempt)))
                time.sleep(min(retry_after, 10.0))
                continue
            if resp.status_code != 200:
                return False, ""
            pages = resp.json().get("query", {}).get("pages", {})
            for page in pages.values():
                ext = page.get("extract") or ""
                if ext:
                    return True, ext
            return True, ""
        except Exception:
            time.sleep(0.5 * (2**attempt))
    return False, ""


def fetch_wikipedia_reception_batch(
    imdb_ids: list[str],
    settings: Settings | None = None,
    max_workers: int = 2,
    max_new_requests: int = 200,
) -> dict[str, dict[str, Any]]:
    """Fetch Wikipedia Critical Response text & fallback RT/MC scores for imdb_ids."""
    cfg = settings or get_settings()
    cache_path = cfg.data_dir / "wiki_reception_cache.jsonl"
    cache = _load_jsonl_cache(cache_path, key_col="imdb_id")

    seen_set: set[str] = set()
    pending: list[str] = []
    for iid in imdb_ids:
        s = str(iid or "").strip()
        if s.startswith("tt") and s not in cache and s not in seen_set:
            seen_set.add(s)
            pending.append(s)

    pending = pending[:max_new_requests] if max_new_requests > 0 else []
    if not pending:
        return cache

    session = requests.Session()
    wiki_titles = _resolve_wikipedia_titles_wikidata(pending, session=session)

    write_lock = threading.Lock()
    rate_lock = threading.Lock()
    thread_local = threading.local()
    last_ts = [0.0]

    def _worker(iid: str) -> dict[str, Any] | None:
        title = wiki_titles.get(iid)
        if not title:
            return {
                "imdb_id": iid,
                "status": "no_wiki",
                "wiki_title": "",
                "reception_text": "",
                "wiki_rt_score": None,
                "wiki_mc_score": None,
            }
        with rate_lock:
            now = time.monotonic()
            wait = 0.35 - (now - last_ts[0])
            if wait > 0:
                time.sleep(wait)
            last_ts[0] = time.monotonic()

        ok, full_text = _fetch_wiki_extract(thread_local, title)
        if not ok:
            return None
        reception = extract_reception_section(full_text)
        rt_val, mc_val = extract_scores_from_text(reception or full_text)
        return {
            "imdb_id": iid,
            "status": "ok" if (reception or rt_val is not None or mc_val is not None) else "empty",
            "wiki_title": title,
            "reception_text": reception,
            "wiki_rt_score": rt_val,
            "wiki_mc_score": mc_val,
        }

    with cache_path.open("a", encoding="utf-8") as fh:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_worker, iid) for iid in pending]
            for fut in as_completed(futures):
                rec = fut.result()
                if rec is None:
                    continue
                with write_lock:
                    cache[rec["imdb_id"]] = rec
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
    return cache


def attach_external_features_to_df(
    df: pd.DataFrame,
    imdb_df: pd.DataFrame,
    omdb_cache: dict[str, dict[str, Any]],
    wiki_cache: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Attach IMDb, OMDb (RT/MC/Awards), and Wikipedia reception columns to a DataFrame."""
    out = df.copy()
    if "imdb_id" not in out.columns:
        out["imdb_id"] = ""
    out["imdb_id"] = out["imdb_id"].fillna("").astype(str).str.strip()

    # Drop previous external columns if re-enriching
    drop_cols = [
        "imdb_rating",
        "imdb_votes",
        "rt_tomatometer",
        "metacritic_score",
        "awards_text",
        "oscar_wins",
        "oscar_noms",
        "award_wins",
        "award_noms",
        "reception_text",
    ]
    out = out.drop(columns=[c for c in drop_cols if c in out.columns])

    if not imdb_df.empty:
        out = out.merge(imdb_df[["imdb_id", "imdb_rating", "imdb_votes"]], on="imdb_id", how="left")
    else:
        out["imdb_rating"] = np.nan
        out["imdb_votes"] = np.nan

    rt_list: list[float] = []
    mc_list: list[float] = []
    awards_list: list[str] = []
    ow_list: list[int] = []
    on_list: list[int] = []
    wins_list: list[int] = []
    noms_list: list[int] = []
    rec_list: list[str] = []
    imdb_r_vals = out["imdb_rating"].tolist()
    imdb_v_vals = out["imdb_votes"].tolist()

    for idx, iid in enumerate(out["imdb_id"].tolist()):
        om = omdb_cache.get(iid, {})
        wk = wiki_cache.get(iid, {})

        # Fill IMDb from OMDb if bulk dataset missed a brand-new 2026 title
        if pd.isna(imdb_r_vals[idx]) and om.get("omdb_imdb_rating") is not None:
            imdb_r_vals[idx] = float(om["omdb_imdb_rating"])
        if pd.isna(imdb_v_vals[idx]) and om.get("omdb_imdb_votes") is not None:
            imdb_v_vals[idx] = float(om["omdb_imdb_votes"])

        rt = om.get("rt_tomatometer")
        if rt is None:
            rt = wk.get("wiki_rt_score")
        mc = om.get("metacritic_score")
        if mc is None:
            mc = wk.get("wiki_mc_score")

        rt_list.append(float(rt) if rt is not None else np.nan)
        mc_list.append(float(mc) if mc is not None else np.nan)
        awards_list.append(str(om.get("awards_text") or ""))
        ow_list.append(int(om.get("oscar_wins") or 0))
        on_list.append(int(om.get("oscar_noms") or 0))
        wins_list.append(int(om.get("award_wins") or 0))
        noms_list.append(int(om.get("award_noms") or 0))
        rec_list.append(str(wk.get("reception_text") or ""))

    out["imdb_rating"] = pd.to_numeric(imdb_r_vals, errors="coerce")
    out["imdb_votes"] = pd.to_numeric(imdb_v_vals, errors="coerce")
    out["rt_tomatometer"] = pd.to_numeric(rt_list, errors="coerce")
    out["metacritic_score"] = pd.to_numeric(mc_list, errors="coerce")
    out["awards_text"] = awards_list
    out["oscar_wins"] = ow_list
    out["oscar_noms"] = on_list
    out["award_wins"] = wins_list
    out["award_noms"] = noms_list
    out["reception_text"] = rec_list
    return out


def run_enrich_external(
    settings: Settings | None = None,
    include_candidates: bool = True,
    max_omdb_requests: int = 900,
    force_imdb: bool = False,
) -> dict[str, dict[str, Any]]:
    """Enrich ratings, watchlist, and candidate pools with IMDb, OMDb, and Wikipedia reception."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()

    targets = ["tmdb_watchlist.parquet", "tmdb_enriched.parquet"]
    if include_candidates:
        targets.extend(
            [
                "tmdb_movie_candidates.parquet",
                "tmdb_tv_candidates.parquet",
                "tmdb_movie_gems.parquet",
                "tmdb_tv_gems.parquet",
            ]
        )

    dfs: dict[str, pd.DataFrame] = {}
    ordered_imdb_ids: list[str] = []
    for fname in targets:
        p = cfg.data_dir / fname
        if p.exists():
            df = pd.read_parquet(p)
            dfs[fname] = df
            if "imdb_id" in df.columns:
                ordered_imdb_ids.extend(df["imdb_id"].dropna().astype(str).tolist())

    imdb_df = ensure_imdb_ratings(cfg, force=force_imdb)
    wiki_cache = fetch_wikipedia_reception_batch(ordered_imdb_ids, settings=cfg)
    omdb_cache = fetch_omdb_batch(
        ordered_imdb_ids, settings=cfg, max_new_requests=max_omdb_requests
    )

    summary: dict[str, dict[str, Any]] = {}
    for fname, df in dfs.items():
        merged = attach_external_features_to_df(df, imdb_df, omdb_cache, wiki_cache)
        merged.to_parquet(cfg.data_dir / fname, index=False)
        n = max(1, len(merged))
        summary[fname] = {
            "rows": len(merged),
            "imdb_pct": round(100.0 * merged["imdb_rating"].notna().sum() / n, 1),
            "rt_pct": round(100.0 * merged["rt_tomatometer"].notna().sum() / n, 1),
            "mc_pct": round(100.0 * merged["metacritic_score"].notna().sum() / n, 1),
            "wiki_pct": round(100.0 * (merged["reception_text"].str.len() > 20).sum() / n, 1),
        }
    return summary
