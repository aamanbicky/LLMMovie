"""Manage incremental user-added ratings, likes, watchlist, and Letterboxd CSV uploads."""

from __future__ import annotations

import json
import os
import threading
import zipfile
from datetime import date, datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import Settings, get_mode_paths, get_settings
from src.enrich_tmdb import TMDBClient, hydrate_tmdb_details
from src.ingest import normalize_title

_DATA_LOCK = threading.RLock()


def _write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def add_user_rating(
    name: str,
    year: int | None,
    rating: float,
    liked: bool = False,
    tmdb_id: int | None = None,
    media_type: str = "movie",
    letterboxd_uri: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Append a user rating (and optional like), remove from user watchlist, and pre-cache TMDB."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()

    if not (0.5 <= rating <= 5.0):
        raise ValueError("Rating must be between 0.5 and 5.0.")

    uri = (letterboxd_uri or "").strip()
    if not uri:
        if tmdb_id is not None:
            uri = f"tmdb:{media_type}:{int(tmdb_id)}"
        else:
            slug = normalize_title(name).replace(" ", "-")
            uri = f"local:{slug}:{year or 'unknown'}"

    today_str = date.today().isoformat()
    user_ratings_path = cfg.data_dir / "user_ratings.csv"
    new_row = pd.DataFrame(
        [
            {
                "Date": today_str,
                "Name": name,
                "Year": int(year) if year is not None else pd.NA,
                "Letterboxd URI": uri,
                "Rating": float(rating),
                "ts": datetime.now(timezone.utc).isoformat(),
            }
        ]
    )
    with _DATA_LOCK:
        if user_ratings_path.exists():
            existing = pd.read_csv(user_ratings_path, encoding="utf-8-sig")
            combined = pd.concat([existing, new_row], ignore_index=True)
            combined = combined.drop_duplicates(subset=["Letterboxd URI"], keep="last")
        else:
            combined = new_row
        _write_csv_atomic(combined, user_ratings_path)

        user_likes_path = cfg.data_dir / "user_likes.csv"
        if liked:
            like_row = pd.DataFrame(
                [
                    {
                        "Date": today_str,
                        "Name": name,
                        "Year": int(year) if year is not None else pd.NA,
                        "Letterboxd URI": uri,
                    }
                ]
            )
            if user_likes_path.exists():
                ex_likes = pd.read_csv(user_likes_path, encoding="utf-8-sig")
                comb_likes = pd.concat([ex_likes, like_row], ignore_index=True)
                comb_likes = comb_likes.drop_duplicates(subset=["Letterboxd URI"], keep="last")
            else:
                comb_likes = like_row
            _write_csv_atomic(comb_likes, user_likes_path)
        elif user_likes_path.exists():
            # Respect explicit un-liking when updating an existing rating
            ex_likes = pd.read_csv(user_likes_path, encoding="utf-8-sig")
            filtered_likes = ex_likes[ex_likes["Letterboxd URI"].astype(str) != str(uri)]
            if len(filtered_likes) != len(ex_likes):
                _write_csv_atomic(filtered_likes, user_likes_path)

        # Remove from user watchlist if rated
        if tmdb_id is not None:
            remove_from_watchlist(media_type=media_type, tmdb_id=int(tmdb_id), settings=cfg)
        else:
            _remove_from_watchlist_by_uri(uri, settings=cfg)

    # Pre-hydrate TMDB cache so enrich skips searching and matches 100%
    if tmdb_id is not None and cfg.tmdb_api_key:
        cache_path = cfg.data_dir / "tmdb_cache.jsonl"
        client = TMDBClient(api_key=cfg.tmdb_api_key, base_url=cfg.tmdb_base_url)
        hydrated = hydrate_tmdb_details(
            client=client,
            tmdb_id=int(tmdb_id),
            media_type=media_type,
            letterboxd_uri=uri,
            match_confidence=100.0,
            match_method="user_direct_tmdb",
        )
        with _DATA_LOCK:
            with cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(hydrated, ensure_ascii=False) + "\n")

    return {
        "Date": today_str,
        "Name": name,
        "Year": year,
        "Rating": float(rating),
        "liked": liked,
        "Letterboxd URI": uri,
        "tmdb_id": tmdb_id,
        "media_type": media_type,
    }


def remove_user_rating(letterboxd_uri: str, settings: Settings | None = None) -> bool:
    """Remove a user-added rating (for Undo)."""
    cfg = settings or get_settings()
    path = cfg.data_dir / "user_ratings.csv"
    with _DATA_LOCK:
        if not path.exists():
            return False
        df = pd.read_csv(path, encoding="utf-8-sig")
        before = len(df)
        df = df[df["Letterboxd URI"].astype(str) != str(letterboxd_uri)]
        _write_csv_atomic(df, path)

        likes_path = cfg.data_dir / "user_likes.csv"
        if likes_path.exists():
            lf = pd.read_csv(likes_path, encoding="utf-8-sig")
            lf = lf[lf["Letterboxd URI"].astype(str) != str(letterboxd_uri)]
            _write_csv_atomic(lf, likes_path)
        return len(df) < before


def get_user_rated_keys(settings: Settings | None = None) -> tuple[set[str], set[str]]:
    """Return (uris, norm_titles) from user_ratings.csv for instant filtering."""
    cfg = settings or get_settings()
    path = cfg.data_dir / "user_ratings.csv"
    if not path.exists():
        return set(), set()
    df = pd.read_csv(path, encoding="utf-8-sig")
    if df.empty:
        return set(), set()
    uris = set(df["Letterboxd URI"].dropna().astype(str))
    titles = {normalize_title(str(n)) for n in df["Name"].dropna()}
    return uris, titles


def add_to_watchlist(
    name: str,
    year: int | None,
    tmdb_id: int,
    media_type: str = "movie",
    snapshot: dict[str, Any] | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Add a title to data/user_watchlist.csv and save score snapshot for instant UI display."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()
    uri = f"tmdb:{media_type}:{int(tmdb_id)}"
    today_str = date.today().isoformat()

    wl_path = cfg.data_dir / "user_watchlist.csv"
    new_row = pd.DataFrame(
        [
            {
                "Date": today_str,
                "Name": name,
                "Year": int(year) if year is not None else pd.NA,
                "Letterboxd URI": uri,
                "tmdb_id": int(tmdb_id),
                "media_type": str(media_type),
                "ts": datetime.now(timezone.utc).isoformat(),
            }
        ]
    )
    with _DATA_LOCK:
        if wl_path.exists():
            existing = pd.read_csv(wl_path, encoding="utf-8-sig")
            combined = pd.concat([existing, new_row], ignore_index=True)
            combined = combined.drop_duplicates(subset=["Letterboxd URI"], keep="last")
        else:
            combined = new_row
        _write_csv_atomic(combined, wl_path)

        snap_rec = {
            "Name": name,
            "Year": year,
            "tmdb_id": int(tmdb_id),
            "media_type": str(media_type),
            "Letterboxd URI": uri,
            "source": "app",
            "pred_rating": (snapshot or {}).get("pred_rating"),
            "p_elite": (snapshot or {}).get("p_elite"),
            "composite_score": (snapshot or {}).get("composite_score"),
            "vote_average": (snapshot or {}).get("vote_average"),
            "genres": (snapshot or {}).get("genres") or [],
            "directors": (snapshot or {}).get("directors") or [],
            "original_language": (snapshot or {}).get("original_language") or "",
            "top_drivers": (snapshot or {}).get("top_drivers") or "+Added in App",
        }
        snap_path = cfg.data_dir / "user_watchlist_snapshot.jsonl"
        with snap_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(snap_rec, ensure_ascii=False) + "\n")

    # Pre-cache TMDB metadata if available
    if cfg.tmdb_api_key:
        cache_path = cfg.data_dir / "tmdb_cache.jsonl"
        client = TMDBClient(api_key=cfg.tmdb_api_key, base_url=cfg.tmdb_base_url)
        try:
            hydrated = hydrate_tmdb_details(
                client=client,
                tmdb_id=int(tmdb_id),
                media_type=media_type,
                letterboxd_uri=uri,
                match_confidence=100.0,
                match_method="user_watchlist_tmdb",
            )
            with _DATA_LOCK:
                with cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(hydrated, ensure_ascii=False) + "\n")
        except Exception:
            pass

    return snap_rec


def _remove_from_watchlist_by_uri(uri: str, settings: Settings | None = None) -> bool:
    cfg = settings or get_settings()
    wl_path = cfg.data_dir / "user_watchlist.csv"
    with _DATA_LOCK:
        if not wl_path.exists():
            return False
        df = pd.read_csv(wl_path, encoding="utf-8-sig")
        before = len(df)
        df = df[df["Letterboxd URI"].astype(str) != str(uri)]
        _write_csv_atomic(df, wl_path)
        return len(df) < before


def remove_from_watchlist(
    media_type: str,
    tmdb_id: int,
    settings: Settings | None = None,
) -> bool:
    """Remove an item from data/user_watchlist.csv by (media_type, tmdb_id)."""
    uri = f"tmdb:{media_type}:{int(tmdb_id)}"
    return _remove_from_watchlist_by_uri(uri, settings=settings)


def get_user_watchlist_items(settings: Settings | None = None) -> list[dict[str, Any]]:
    """Return active in-app watchlist items enriched with their latest score snapshot."""
    cfg = settings or get_settings()
    wl_path = cfg.data_dir / "user_watchlist.csv"
    if not wl_path.exists():
        return []
    df = pd.read_csv(wl_path, encoding="utf-8-sig")
    if df.empty:
        return []

    snaps: dict[str, dict[str, Any]] = {}
    snap_path = cfg.data_dir / "user_watchlist_snapshot.jsonl"
    if snap_path.exists():
        with snap_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("Letterboxd URI"):
                    snaps[str(rec["Letterboxd URI"])] = rec

    out: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        uri = str(row["Letterboxd URI"])
        rec = dict(snaps.get(uri, {}))
        rec.setdefault("Name", str(row["Name"]))
        rec.setdefault("Year", int(row["Year"]) if pd.notna(row["Year"]) else None)
        rec.setdefault("tmdb_id", int(row["tmdb_id"]) if pd.notna(row.get("tmdb_id")) else None)
        rec.setdefault("media_type", str(row.get("media_type") or "movie"))
        rec["Letterboxd URI"] = uri
        rec["source"] = "app"
        out.append(rec)
    return out


def export_user_watchlist_csv(settings: Settings | None = None) -> str:
    """Export in-app watchlist additions as a Letterboxd-importable CSV (Title,Year,tmdbID)."""
    items = get_user_watchlist_items(settings)
    rows = [
        {
            "Title": it.get("Name", ""),
            "Year": it.get("Year") if it.get("Year") is not None else "",
            "tmdbID": it.get("tmdb_id") if it.get("tmdb_id") is not None else "",
        }
        for it in items
    ]
    return pd.DataFrame(rows, columns=["Title", "Year", "tmdbID"]).to_csv(index=False)


def count_pending_changes(
    settings: Settings | None = None,
    mode: str | None = None,
) -> int:
    """Count ratings, watchlist additions, and dismissals recorded since last train."""
    cfg = settings or get_settings()
    candidate_metas: list[Path] = []
    if mode in {"standard", "datadriven"}:
        candidate_metas.append(Path(get_mode_paths(cfg, mode)["metadata"]))
    else:
        candidate_metas.extend(
            [
                cfg.models_dir / "metadata.json",
                cfg.models_dir / "metadata_datadriven.json",
            ]
        )

    trained_at: str | None = None
    for meta_path in candidate_metas:
        if not meta_path.exists():
            continue
        try:
            ts = json.loads(meta_path.read_text(encoding="utf-8")).get("trained_at")
            if ts and (trained_at is None or str(ts) > trained_at):
                trained_at = str(ts)
        except Exception:
            continue

    count = 0
    with _DATA_LOCK:
        for fname in ("user_ratings.csv", "user_watchlist.csv", "feedback.csv"):
            p = cfg.data_dir / fname
            if not p.exists():
                continue
            df = pd.read_csv(p)
            if df.empty:
                continue
            if trained_at and "ts" in df.columns:
                count += int((df["ts"].fillna("") > trained_at).sum())
            elif not trained_at:
                count += len(df)
    return count


def import_letterboxd_upload(
    filename: str,
    content: bytes,
    settings: Settings | None = None,
) -> list[str]:
    """Import an uploaded Letterboxd .zip export or individual CSV into letterboxd_dir."""
    cfg = settings or get_settings()
    cfg.letterboxd_dir.mkdir(parents=True, exist_ok=True)
    updated: list[str] = []

    allowed = {"ratings.csv", "watched.csv", "watchlist.csv", "likes/films.csv"}
    lower_name = filename.lower()

    if lower_name.endswith(".zip"):
        with zipfile.ZipFile(BytesIO(content)) as zf:
            for member in zf.namelist():
                norm_member = member.lstrip("./")
                for target in allowed:
                    if norm_member == target or norm_member.endswith("/" + target):
                        dest = cfg.letterboxd_dir / target
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(zf.read(member))
                        updated.append(target)
    elif lower_name in {"ratings.csv", "watched.csv", "watchlist.csv"}:
        dest = cfg.letterboxd_dir / lower_name
        dest.write_bytes(content)
        updated.append(lower_name)
    elif lower_name == "films.csv":
        dest = cfg.letterboxd_dir / "likes" / "films.csv"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        updated.append("likes/films.csv")
    else:
        raise ValueError(
            "Unsupported file. Upload a Letterboxd .zip export or ratings.csv / watched.csv / watchlist.csv."
        )

    if not updated:
        raise ValueError("No recognized Letterboxd CSV files found in upload.")
    return updated
