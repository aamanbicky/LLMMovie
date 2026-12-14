"""Parse, normalize, and merge Letterboxd export CSVs into canonical tables."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

from src.config import Settings, get_settings

_PUNCT_RE = re.compile(r"[^\w\s-]")
_WS_RE = re.compile(r"\s+")


def normalize_title(title: str | None) -> str:
    """Deterministically normalize a title for fuzzy/exact matching.

    Applies NFKC normalization, strips combining diacritics via NFKD,
    converts en/em-dashes to ASCII hyphens, strips punctuation, and
    collapses whitespace in lowercase.
    """
    if not isinstance(title, str):
        return ""
    text = unicodedata.normalize("NFKC", title)
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    text = text.replace("-", " ")
    text = _WS_RE.sub(" ", text).strip()
    return text


def assign_rating_bin(rating: float) -> str:
    """Map continuous star rating to stratified CV bin."""
    if rating <= 2.5:
        return "<=2.5"
    if rating <= 3.0:
        return "3.0"
    if rating <= 3.5:
        return "3.5"
    if rating <= 4.0:
        return "4.0"
    return ">=4.5"


def _read_letterboxd_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if "Year" in df.columns:
        df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    if "Rating" in df.columns:
        df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce").astype("float64")
    if "Name" in df.columns:
        df["Name"] = df["Name"].astype(str)
        df["norm_title"] = df["Name"].map(normalize_title)
    if "Letterboxd URI" in df.columns:
        df["Letterboxd URI"] = df["Letterboxd URI"].astype(str).str.strip()
        if "Date" in df.columns:
            df = df.sort_values("Date", na_position="first")
        df = df.drop_duplicates(subset=["Letterboxd URI"], keep="last").reset_index(drop=True)
    return df


def run_ingest(settings: Settings | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Ingest ratings, watched, watchlist, and likes CSVs; save master parquet."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()

    ratings_df = _read_letterboxd_csv(cfg.letterboxd_dir / "ratings.csv")
    watched_df = _read_letterboxd_csv(cfg.letterboxd_dir / "watched.csv")
    watchlist_df = _read_letterboxd_csv(cfg.letterboxd_dir / "watchlist.csv")
    watchlist_df["source"] = "letterboxd"
    likes_df = _read_letterboxd_csv(cfg.letterboxd_dir / "likes" / "films.csv")

    # Merge incremental user watchlist additions (separate from Letterboxd export)
    user_wl_path = cfg.data_dir / "user_watchlist.csv"
    if user_wl_path.exists():
        user_wl = _read_letterboxd_csv(user_wl_path)
        if not user_wl.empty:
            user_wl = user_wl[["Date", "Name", "Year", "Letterboxd URI", "norm_title"]].copy()
            user_wl["source"] = "app"
            watchlist_df = pd.concat([watchlist_df, user_wl], ignore_index=True)
            watchlist_df = watchlist_df.drop_duplicates(
                subset=["Letterboxd URI"], keep="last"
            ).reset_index(drop=True)

    # Merge incremental user ratings/likes added via the web UI
    user_ratings_path = cfg.data_dir / "user_ratings.csv"
    if user_ratings_path.exists():
        user_r = _read_letterboxd_csv(user_ratings_path)
        ratings_df = pd.concat([ratings_df, user_r], ignore_index=True)
        ratings_df = ratings_df.sort_values("Date", na_position="first")
        ratings_df = ratings_df.drop_duplicates(subset=["Letterboxd URI"], keep="last").reset_index(
            drop=True
        )
        # Ensure user-rated titles are in watched and removed from watchlist
        user_w = user_r[["Date", "Name", "Year", "Letterboxd URI", "norm_title"]].copy()
        watched_df = pd.concat([watched_df, user_w], ignore_index=True)
        watched_df = watched_df.drop_duplicates(subset=["Letterboxd URI"], keep="last").reset_index(
            drop=True
        )
        rated_uris = set(user_r["Letterboxd URI"].dropna())
        rated_titles = set(user_r["norm_title"].dropna())
        watchlist_df = watchlist_df[
            (~watchlist_df["Letterboxd URI"].isin(rated_uris))
            & (~watchlist_df["norm_title"].isin(rated_titles))
        ].reset_index(drop=True)

    user_likes_path = cfg.data_dir / "user_likes.csv"
    if user_likes_path.exists():
        user_l = _read_letterboxd_csv(user_likes_path)
        likes_df = pd.concat([likes_df, user_l], ignore_index=True)
        likes_df = likes_df.drop_duplicates(subset=["Letterboxd URI"], keep="last").reset_index(
            drop=True
        )

    liked_uris = set(likes_df["Letterboxd URI"].dropna())
    liked_keys = set(zip(likes_df["norm_title"], likes_df["Year"].fillna(-1).astype(int)))

    def _is_liked(row: pd.Series) -> bool:
        if row["Letterboxd URI"] in liked_uris:
            return True
        yr = int(row["Year"]) if pd.notna(row["Year"]) else -1
        return (row["norm_title"], yr) in liked_keys

    ratings_df["is_liked"] = ratings_df.apply(_is_liked, axis=1)
    cutoff = pd.Timestamp(cfg.temporal_cutoff)
    ratings_df["is_live_2026"] = ratings_df["Date"] >= cutoff
    ratings_df["is_elite"] = (
        (ratings_df["Rating"] >= cfg.elite_threshold) | ratings_df["is_liked"]
    ).astype(int)
    ratings_df["rating_bin"] = ratings_df["Rating"].map(assign_rating_bin)

    ratings_df.to_parquet(cfg.data_dir / "letterboxd_master.parquet", index=False)
    watched_df.to_parquet(cfg.data_dir / "letterboxd_watched.parquet", index=False)
    watchlist_df.to_parquet(cfg.data_dir / "letterboxd_watchlist.parquet", index=False)

    return ratings_df, watched_df, watchlist_df
