"""Persistent user feedback (dismiss / undo_dismiss) for instant filtering & learning."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from src.config import Settings, get_settings

FEEDBACK_COLS = ["ts", "tmdb_id", "media_type", "action"]

_CANDIDATE_PARQUETS = (
    "tmdb_movie_candidates.parquet",
    "tmdb_tv_candidates.parquet",
    "tmdb_movie_gems.parquet",
    "tmdb_tv_gems.parquet",
    "tmdb_watchlist.parquet",
)


def _snapshot_dismissed_meta(tmdb_id: int, media_type: str, cfg: Settings) -> None:
    """Persist metadata of a dismissed candidate if present in cached parquets."""
    meta_path = cfg.data_dir / "dismissed_meta.jsonl"
    existing_keys: set[tuple[str, int]] = set()
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    existing_keys.add((str(rec.get("media_type", "movie")), int(rec["tmdb_id"])))
                except Exception:
                    continue
    if (media_type, int(tmdb_id)) in existing_keys:
        return

    for fname in _CANDIDATE_PARQUETS:
        p = cfg.data_dir / fname
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        if df.empty or "tmdb_id" not in df.columns:
            continue
        m_col = df["media_type"].astype(str) if "media_type" in df.columns else pd.Series(["movie"] * len(df))
        match = df[(df["tmdb_id"] == int(tmdb_id)) & (m_col == str(media_type))]
        if not match.empty:
            row = match.iloc[0]
            rec: dict[str, Any] = {
                "tmdb_id": int(tmdb_id),
                "media_type": str(media_type),
                "tmdb_title": str(row.get("tmdb_title") or row.get("Name") or ""),
                "release_year": int(row["release_year"]) if pd.notna(row.get("release_year")) else None,
                "genres": list(row.get("genres")) if row.get("genres") is not None else [],
                "directors": list(row.get("directors")) if row.get("directors") is not None else [],
                "keywords": list(row.get("keywords")) if row.get("keywords") is not None else [],
                "tagline": str(row.get("tagline") or ""),
                "overview": str(row.get("overview") or ""),
            }
            with meta_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return


def record_feedback(
    tmdb_id: int,
    media_type: str,
    action: str,
    settings: Settings | None = None,
) -> dict[str, object]:
    """Append a dismiss or undo_dismiss event to data/feedback.csv."""
    if action not in {"dismiss", "undo_dismiss"}:
        raise ValueError(f"Unsupported feedback action: {action}")
    cfg = settings or get_settings()
    cfg.ensure_dirs()
    path = cfg.data_dir / "feedback.csv"
    row = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "tmdb_id": int(tmdb_id),
        "media_type": str(media_type),
        "action": action,
    }
    df_new = pd.DataFrame([row])
    if path.exists():
        df_old = pd.read_csv(path)
        df_all = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_all = df_new
    df_all.to_csv(path, index=False)
    if action == "dismiss":
        _snapshot_dismissed_meta(int(tmdb_id), str(media_type), cfg)
    return row


def hidden_ids(settings: Settings | None = None) -> set[tuple[str, int]]:
    """Return set of (media_type, tmdb_id) currently dismissed by the user."""
    cfg = settings or get_settings()
    path = cfg.data_dir / "feedback.csv"
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    if df.empty:
        return set()
    latest = df.drop_duplicates(subset=["media_type", "tmdb_id"], keep="last")
    dismissed = latest[latest["action"] == "dismiss"]
    return {
        (str(r["media_type"]), int(r["tmdb_id"]))
        for _, r in dismissed.iterrows()
        if pd.notna(r["tmdb_id"])
    }


def load_dismissed_records(settings: Settings | None = None) -> pd.DataFrame:
    """Return metadata DataFrame for currently dismissed items found in caches or snapshots."""
    cfg = settings or get_settings()
    dismissed = hidden_ids(cfg)
    if not dismissed:
        return pd.DataFrame()

    rows_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    meta_path = cfg.data_dir / "dismissed_meta.jsonl"
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    k = (str(rec.get("media_type", "movie")), int(rec["tmdb_id"]))
                    if k in dismissed:
                        rows_by_key[k] = rec
                except Exception:
                    continue

    missing_keys = dismissed - set(rows_by_key.keys())
    if missing_keys:
        for fname in _CANDIDATE_PARQUETS:
            p = cfg.data_dir / fname
            if not p.exists():
                continue
            df = pd.read_parquet(p)
            if df.empty or "tmdb_id" not in df.columns:
                continue
            m_col = df["media_type"].astype(str) if "media_type" in df.columns else pd.Series(["movie"] * len(df))
            for idx, r in df.iterrows():
                if pd.isna(r["tmdb_id"]):
                    continue
                k = (str(m_col.iloc[idx]), int(r["tmdb_id"]))
                if k in missing_keys and k not in rows_by_key:
                    rows_by_key[k] = r.to_dict()

    if not rows_by_key:
        return pd.DataFrame()
    return pd.DataFrame(list(rows_by_key.values())).reset_index(drop=True)
