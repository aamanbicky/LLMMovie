"""Leak-free feature engineering, cached plot/reception embeddings, mood probes, and ColumnTransformer."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.cf_movielens import attach_cf_features_to_df
from src.config import Settings, get_settings

TMDB_MOVIE_GENRES: list[str] = [
    "Action",
    "Adventure",
    "Animation",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "Fantasy",
    "History",
    "Horror",
    "Music",
    "Mystery",
    "Romance",
    "Science Fiction",
    "TV Movie",
    "Thriller",
    "War",
    "Western",
]

TV_GENRE_MAP: dict[str, list[str]] = {
    "Sci-Fi & Fantasy": ["Science Fiction", "Fantasy"],
    "Action & Adventure": ["Action", "Adventure"],
    "War & Politics": ["War", "Drama"],
}

TOP_LANGUAGES: list[str] = ["en", "hi", "ko", "ja", "fr", "es", "de"]
TOP_COUNTRIES: list[str] = ["US", "IN", "GB", "KR", "JP", "FR", "CA", "DE"]

AESTHETIC_PROBES: dict[str, str] = {
    "vibe_cinematography": (
        "stunning cinematography, visual masterpiece, evocative lighting, framing, "
        "camera work, shot composition, painterly visuals"
    ),
    "vibe_score_sound": (
        "haunting musical score, unforgettable soundtrack, atmospheric sound design, "
        "evocative music, immersive audio"
    ),
    "vibe_storytelling": (
        "masterful storytelling, layered screenplay, rich character study, "
        "intricate narrative, compelling writing, nuanced script"
    ),
    "vibe_gloomy_bleak": (
        "gloomy atmosphere, bleak mood, melancholic, somber, brooding, "
        "dark existential dread,rainy noir tone"
    ),
    "vibe_slowburn_tension": (
        "slow-burn tension, psychological dread, eerie, unsettling, "
        "suffocating suspense, haunting mystery"
    ),
    "vibe_philosophical_art": (
        "philosophical, thought-provoking, surreal, poetic, arthouse cinema, "
        "emotionally devastating, profound"
    ),
    "vibe_visceral_gritty": (
        "gritty realism, visceral intensity, raw, uncompromising, "
        "intense crime or war drama, relentless pacing"
    ),
    "vibe_campy_formulaic": (
        "formulaic, predictable clichés, shallow plot, slapstick comedy, "
        "mindless spectacle, cheesy, generic blockbuster"
    ),
}

PROBE_COLS: list[str] = list(AESTHETIC_PROBES.keys())

DEFAULT_PROBE_LABELS: dict[str, str] = {
    "vibe_cinematography": "Cinematography Praise",
    "vibe_score_sound": "Musical Score Praise",
    "vibe_storytelling": "Storytelling Praise",
    "vibe_gloomy_bleak": "Gloomy/Bleak Atmosphere",
    "vibe_slowburn_tension": "Slow-Burn Tension",
    "vibe_philosophical_art": "Philosophical/Arthouse",
    "vibe_visceral_gritty": "Gritty/Visceral Tone",
    "vibe_campy_formulaic": "Mainstream Style",
}

NUMERIC_COLS: list[str] = [
    "release_year",
    "runtime_min",
    "runtime_media_norm",
    "vote_average",
    "vote_average_media_norm",
    "log_vote_count",
    "log_popularity",
    "bayesian_tmdb_score",
    "imdb_rating",
    "imdb_rating_media_norm",
    "log_imdb_votes",
    "bayesian_imdb_score",
    "rt_tomatometer",
    "metacritic_score",
    "imdb_missing",
    "rt_missing",
    "mc_missing",
    "reception_missing",
    "consensus_mean",
    "consensus_std",
    "consensus_min",
    "critic_vs_crowd_gap",
    "rt_vs_mc_gap",
    "imdb_vs_tmdb_gap",
    "oscar_wins",
    "oscar_noms",
    "log_award_wins",
    "log_award_noms",
    "is_tv_format",
    "is_live_calibration",
    "num_genres",
    "num_keywords",
    "overview_len",
    "cf_missing",
    "cf_ml_mean",
    "cf_ml_log_votes",
    "cf_ml_bias",
]

_ST_MODEL_CACHE: dict[str, Any] = {}
_PROBE_EMB_CACHE: dict[tuple[str, str], np.ndarray] = {}


def get_probes_path(settings: Settings | None = None) -> Path:
    cfg = settings or get_settings()
    return cfg.data_dir / "custom_probes.json"


def _probe_hash(prompts: list[str]) -> str:
    payload = json.dumps(prompts, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_aesthetic_probes(settings: Settings | None = None) -> list[dict[str, Any]]:
    """Return the 8 active aesthetic probes (custom overrides merged over defaults)."""
    cfg = settings or get_settings()
    path = get_probes_path(cfg)
    custom: dict[str, dict[str, str]] = {}
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                custom = raw
            elif isinstance(raw, list):
                custom = {str(it["key"]): it for it in raw if isinstance(it, dict) and "key" in it}
        except Exception:
            custom = {}

    items: list[dict[str, Any]] = []
    for key in PROBE_COLS:
        def_label = DEFAULT_PROBE_LABELS.get(key, key)
        def_prompt = AESTHETIC_PROBES[key]
        entry = custom.get(key, {})
        label = str(entry.get("label") or def_label).strip() or def_label
        prompt = str(entry.get("prompt") or def_prompt).strip() or def_prompt
        items.append(
            {
                "key": key,
                "label": label,
                "prompt": prompt,
                "default_label": def_label,
                "default_prompt": def_prompt,
                "is_custom": (label != def_label) or (prompt != def_prompt),
            }
        )
    return items


def get_active_probe_map(settings: Settings | None = None) -> dict[str, str]:
    """Return ordered {probe_key: prompt_text} using any user-edited overrides."""
    return {it["key"]: it["prompt"] for it in load_aesthetic_probes(settings)}


def get_active_probe_labels(settings: Settings | None = None) -> dict[str, str]:
    """Return ordered {probe_key: display_label} using any user-edited overrides."""
    return {it["key"]: it["label"] for it in load_aesthetic_probes(settings)}


def save_aesthetic_probes(
    items: list[dict[str, Any]] | dict[str, dict[str, Any]],
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Persist custom probe labels & prompts and invalidate in-memory probe cache."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()
    incoming: dict[str, dict[str, Any]] = (
        {str(it["key"]): it for it in items if isinstance(it, dict) and "key" in it}
        if isinstance(items, list)
        else {str(k): v for k, v in items.items()}
    )
    payload: dict[str, dict[str, str]] = {}
    for key in PROBE_COLS:
        def_label = DEFAULT_PROBE_LABELS.get(key, key)
        def_prompt = AESTHETIC_PROBES[key]
        entry = incoming.get(key, {})
        label = str(entry.get("label") or def_label).strip() or def_label
        prompt = str(entry.get("prompt") or def_prompt).strip() or def_prompt
        payload[key] = {"label": label[:80], "prompt": prompt[:500]}

    get_probes_path(cfg).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _PROBE_EMB_CACHE.clear()
    return load_aesthetic_probes(cfg)


def reset_aesthetic_probes(settings: Settings | None = None) -> list[dict[str, Any]]:
    """Restore default 8 aesthetic probes by removing custom_probes.json."""
    cfg = settings or get_settings()
    path = get_probes_path(cfg)
    if path.exists():
        path.unlink()
    _PROBE_EMB_CACHE.clear()
    return load_aesthetic_probes(cfg)


def _canonicalize_genres(raw_genres: Any) -> list[str]:
    if raw_genres is None or (isinstance(raw_genres, float) and np.isnan(raw_genres)):
        return []
    out: list[str] = []
    for g in list(raw_genres):
        if g in TV_GENRE_MAP:
            out.extend(TV_GENRE_MAP[g])
        else:
            out.append(str(g))
    return list(dict.fromkeys(out))


def _to_list(val: Any) -> list[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    if isinstance(val, (list, tuple, np.ndarray)):
        return [str(x) for x in val if x is not None and str(x).strip()]
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return []
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(x) for x in parsed if str(x).strip()]
            except json.JSONDecodeError:
                pass
        return [x.strip() for x in s.split(",") if x.strip()]
    return []


def build_semantic_text(row: pd.Series) -> str:
    """Construct clean semantic text for dense plot/craft embedding encoding."""
    title = str(row.get("tmdb_title") or row.get("Name") or "")
    year = row.get("release_year")
    year_str = str(int(year)) if pd.notna(year) else "unknown"
    genres_csv = ", ".join(_canonicalize_genres(_to_list(row.get("genres")))) or "None"
    directors_csv = ", ".join(_to_list(row.get("directors"))) or "Unknown"
    dop_csv = ", ".join(_to_list(row.get("cinematographers")))
    comp_csv = ", ".join(_to_list(row.get("composers")))
    cast_csv = ", ".join(_to_list(row.get("top_cast"))[:4])
    keywords_csv = ", ".join(_to_list(row.get("keywords"))) or "None"
    tagline = str(row.get("tagline") or "").strip()
    overview = str(row.get("overview") or "").strip()
    craft_bits = []
    if cast_csv:
        craft_bits.append(f"Starring: {cast_csv}.")
    if dop_csv:
        craft_bits.append(f"Cinematography: {dop_csv}.")
    if comp_csv:
        craft_bits.append(f"Music: {comp_csv}.")
    craft_str = " ".join(craft_bits)
    return (
        f"{title} ({year_str}). Genres: {genres_csv}. "
        f"Directed by: {directors_csv}. {craft_str} Keywords: {keywords_csv}. "
        f"{tagline} {overview}"
    ).strip()


def build_reception_text(row: pd.Series) -> str:
    """Construct critic reception & review text for dense taste/mood embedding."""
    title = str(row.get("tmdb_title") or row.get("Name") or "")
    year = row.get("release_year")
    year_str = str(int(year)) if pd.notna(year) else "unknown"
    wiki_rec = str(row.get("reception_text") or "").strip()
    tmdb_rev = str(row.get("tmdb_reviews") or "").strip()
    awards = str(row.get("awards_text") or "").strip()
    combined = " ".join(part for part in (wiki_rec, tmdb_rev, awards) if part).strip()
    if len(combined) >= 40:
        return f"{title} ({year_str}) critical reception: {combined[:2400]}"
    return build_semantic_text(row)


def _detect_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    # Use CPU on macOS to prevent Metal/MPS + LightGBM OpenMP deadlocks in shared processes
    return "cpu"


def _get_sentence_transformer(model_name: str) -> Any:
    if model_name not in _ST_MODEL_CACHE:
        import torch
        from sentence_transformers import SentenceTransformer

        if torch.get_num_threads() > 1:
            torch.set_num_threads(1)
        device = _detect_device()
        try:
            _ST_MODEL_CACHE[model_name] = SentenceTransformer(
                model_name, device=device, local_files_only=True
            )
        except Exception:
            _ST_MODEL_CACHE[model_name] = SentenceTransformer(model_name, device=device)
    return _ST_MODEL_CACHE[model_name]


def compute_probe_scores(
    embeddings: np.ndarray,
    settings: Settings | None = None,
) -> np.ndarray:
    """Compute zero-shot cosine similarities against active aesthetic probes."""
    if embeddings.size == 0:
        return np.zeros((0, len(PROBE_COLS)), dtype=np.float32)
    cfg = settings or get_settings()
    model_name = cfg.embedding_model
    active_map = get_active_probe_map(cfg)
    prompts = [active_map[k] for k in PROBE_COLS]
    p_hash = _probe_hash(prompts)
    cache_key = (model_name, p_hash)

    if cache_key not in _PROBE_EMB_CACHE:
        st = _get_sentence_transformer(model_name)
        p_emb = st.encode(prompts, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
        _PROBE_EMB_CACHE[cache_key] = np.asarray(p_emb, dtype=np.float32)

    probe_mat = _PROBE_EMB_CACHE[cache_key]
    if embeddings.shape[1] != probe_mat.shape[1]:
        return np.zeros((embeddings.shape[0], len(PROBE_COLS)), dtype=np.float32)
    return np.asarray(embeddings @ probe_mat.T, dtype=np.float32)


def compute_or_load_embeddings(
    df: pd.DataFrame,
    cache_npy: Path,
    settings: Settings | None = None,
    id_col: str = "tmdb_id",
    force: bool = False,
    text_mode: str = "plot",
) -> np.ndarray:
    """Compute or load cached L2-normalized dense embeddings for plot or critic reception."""
    cfg = settings or get_settings()
    sidecar_path = cache_npy.with_suffix(".ids.json")
    item_ids = [str(x) for x in df[id_col].tolist()]

    if not force and cache_npy.exists() and sidecar_path.exists():
        cached_ids = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if cached_ids == item_ids:
            arr = np.load(cache_npy)
            if arr.shape[0] == len(item_ids):
                return arr.astype(np.float32)

    builder = build_reception_text if text_mode == "reception" else build_semantic_text
    texts = [builder(row) for _, row in df.iterrows()]
    model = _get_sentence_transformer(cfg.embedding_model)
    embeddings = model.encode(
        texts,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    arr = np.asarray(embeddings, dtype=np.float32)
    cache_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_npy, arr)
    sidecar_path.write_text(json.dumps(item_ids), encoding="utf-8")
    return arr


def _reception_cache_path(plot_cache_npy: Path) -> Path:
    return plot_cache_npy.with_name(f"{plot_cache_npy.stem}_rec.npy")


def _probe_cache_path(plot_cache_npy: Path) -> Path:
    return plot_cache_npy.with_name(f"{plot_cache_npy.stem}_probes.npy")


def compute_or_load_dual_embeddings(
    df: pd.DataFrame,
    plot_cache_npy: Path,
    settings: Settings | None = None,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load/compute plot embeddings, reception embeddings, and aesthetic probe scores."""
    cfg = settings or get_settings()
    plot_emb = compute_or_load_embeddings(
        df, plot_cache_npy, settings=cfg, force=force, text_mode="plot"
    )
    rec_emb = compute_or_load_embeddings(
        df, _reception_cache_path(plot_cache_npy), settings=cfg, force=force, text_mode="reception"
    )

    probe_npy = _probe_cache_path(plot_cache_npy)
    probe_ids_path = probe_npy.with_suffix(".ids.json")
    item_ids = [str(x) for x in df["tmdb_id"].tolist()]
    active_prompts = [get_active_probe_map(cfg)[k] for k in PROBE_COLS]
    active_hash = _probe_hash(active_prompts)
    default_hash = _probe_hash([AESTHETIC_PROBES[k] for k in PROBE_COLS])

    if not force and probe_npy.exists() and probe_ids_path.exists():
        meta = json.loads(probe_ids_path.read_text(encoding="utf-8"))
        ids_match = (
            meta == item_ids and active_hash == default_hash
            if isinstance(meta, list)
            else (
                isinstance(meta, dict)
                and meta.get("ids") == item_ids
                and meta.get("probe_hash") == active_hash
            )
        )
        if ids_match:
            arr = np.load(probe_npy).astype(np.float32)
            if arr.shape == (len(item_ids), len(PROBE_COLS)):
                return plot_emb, rec_emb, arr

    probe_scores = compute_probe_scores(rec_emb, settings=cfg)
    probe_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(probe_npy, probe_scores)
    probe_ids_path.write_text(
        json.dumps({"ids": item_ids, "probe_hash": active_hash}), encoding="utf-8"
    )
    return plot_emb, rec_emb, probe_scores


def get_categorical_cols() -> list[str]:
    """Return ordered list of binary genre, language, and country columns."""
    genre_cols = [f"genre_{g.lower().replace(' ', '_')}" for g in TMDB_MOVIE_GENRES]
    lang_cols = [f"lang_{l}" for l in [*TOP_LANGUAGES, "other"]]
    country_cols = [f"country_{c}" for c in [*TOP_COUNTRIES, "other"]]
    return genre_cols + lang_cols + country_cols


def _col_series(df: pd.DataFrame, col: str, default: Any = np.nan) -> pd.Series:
    if col in df.columns:
        return df[col]
    return pd.Series([default] * len(df), index=df.index)


def build_tabular_dataframe(
    df: pd.DataFrame,
    probe_scores: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build leak-free tabular, multi-platform rating, craft, and mood probe features."""
    out = pd.DataFrame(index=df.index)
    n = len(df)

    release_year = pd.to_numeric(_col_series(df, "release_year"), errors="coerce")
    runtime_raw = pd.to_numeric(_col_series(df, "runtime_min"), errors="coerce")
    vote_avg = pd.to_numeric(_col_series(df, "vote_average"), errors="coerce")
    vote_cnt = pd.to_numeric(_col_series(df, "vote_count"), errors="coerce").fillna(0.0).clip(lower=0.0)
    pop = pd.to_numeric(_col_series(df, "popularity"), errors="coerce").fillna(0.0).clip(lower=0.0)

    imdb_r = pd.to_numeric(_col_series(df, "imdb_rating"), errors="coerce")
    imdb_v = pd.to_numeric(_col_series(df, "imdb_votes"), errors="coerce").fillna(0.0).clip(lower=0.0)
    rt_score = pd.to_numeric(_col_series(df, "rt_tomatometer"), errors="coerce")
    mc_score = pd.to_numeric(_col_series(df, "metacritic_score"), errors="coerce")

    oscar_wins = pd.to_numeric(_col_series(df, "oscar_wins", 0), errors="coerce").fillna(0.0).clip(lower=0.0)
    oscar_noms = pd.to_numeric(_col_series(df, "oscar_noms", 0), errors="coerce").fillna(0.0).clip(lower=0.0)
    award_wins = pd.to_numeric(_col_series(df, "award_wins", 0), errors="coerce").fillna(0.0).clip(lower=0.0)
    award_noms = pd.to_numeric(_col_series(df, "award_noms", 0), errors="coerce").fillna(0.0).clip(lower=0.0)

    media_series = _col_series(df, "media_type", "movie").astype(str)
    is_tv = (media_series == "tv").astype(float)

    out["release_year"] = release_year
    out["runtime_min"] = runtime_raw.clip(lower=20.0, upper=240.0)
    # Within-media normalized runtime & crowd scores so TV episodes/ratings transfer cleanly
    tv_rt_norm = ((runtime_raw - 48.0) / 15.0).clip(lower=-3.0, upper=3.0)
    mv_rt_norm = ((runtime_raw - 115.0) / 25.0).clip(lower=-3.0, upper=3.0)
    out["runtime_media_norm"] = np.where(is_tv > 0.5, tv_rt_norm, mv_rt_norm)

    out["vote_average"] = vote_avg
    out["vote_average_media_norm"] = vote_avg - np.where(is_tv > 0.5, 7.6, 6.9)
    out["log_vote_count"] = np.log1p(vote_cnt)
    out["log_popularity"] = np.log1p(pop)
    out["bayesian_tmdb_score"] = (vote_cnt * vote_avg.fillna(6.5) + 500.0 * 6.5) / (
        vote_cnt + 500.0
    )

    out["imdb_rating"] = imdb_r
    out["imdb_rating_media_norm"] = imdb_r - np.where(is_tv > 0.5, 7.8, 7.0)
    out["log_imdb_votes"] = np.log1p(imdb_v)
    out["bayesian_imdb_score"] = (imdb_v * imdb_r.fillna(6.8) + 2000.0 * 6.8) / (
        imdb_v + 2000.0
    )
    out["rt_tomatometer"] = rt_score
    out["metacritic_score"] = mc_score
    out["imdb_missing"] = imdb_r.isna().astype(float)
    out["rt_missing"] = rt_score.isna().astype(float)
    out["mc_missing"] = mc_score.isna().astype(float)

    wiki_rec_s = _col_series(df, "reception_text", "").fillna("").astype(str).str.strip()
    tmdb_rev_s = _col_series(df, "tmdb_reviews", "").fillna("").astype(str).str.strip()
    out["reception_missing"] = ((wiki_rec_s.str.len() + tmdb_rev_s.str.len()) < 40).astype(float)

    # Normalized 0-10 scores for cross-platform consensus & disagreement features
    tmdb_10 = vote_avg.to_numpy(dtype=np.float64)
    imdb_10 = imdb_r.to_numpy(dtype=np.float64)
    rt_10 = rt_score.to_numpy(dtype=np.float64) / 10.0
    mc_10 = mc_score.to_numpy(dtype=np.float64) / 10.0

    stacked = np.vstack([tmdb_10, imdb_10, rt_10, mc_10])  # shape (4, n)
    valid_cnt = np.sum(~np.isnan(stacked), axis=0)
    with np.errstate(all="ignore"):
        c_mean = np.nanmean(stacked, axis=0)
        c_std = np.where(valid_cnt >= 2, np.nanstd(stacked, axis=0), 0.0)
        c_min = np.nanmin(stacked, axis=0)

    out["consensus_mean"] = c_mean
    out["consensus_std"] = np.where(np.isnan(c_std), 0.0, c_std)
    out["consensus_min"] = c_min

    # Disagreement gaps (default 0.0 when a pair isn't observed so missing != extreme)
    critic_10 = np.where(~np.isnan(mc_10), mc_10, rt_10)
    crowd_10 = np.where(~np.isnan(imdb_10), imdb_10, tmdb_10)
    out["critic_vs_crowd_gap"] = np.where(
        (~np.isnan(critic_10)) & (~np.isnan(crowd_10)), critic_10 - crowd_10, 0.0
    )
    out["rt_vs_mc_gap"] = np.where(
        (~np.isnan(rt_10)) & (~np.isnan(mc_10)), rt_10 - mc_10, 0.0
    )
    out["imdb_vs_tmdb_gap"] = np.where(
        (~np.isnan(imdb_10)) & (~np.isnan(tmdb_10)), imdb_10 - tmdb_10, 0.0
    )

    out["oscar_wins"] = oscar_wins
    out["oscar_noms"] = oscar_noms
    out["log_award_wins"] = np.log1p(award_wins)
    out["log_award_noms"] = np.log1p(award_noms)

    out["is_tv_format"] = is_tv
    if "is_live_2026" in df.columns:
        out["is_live_calibration"] = df["is_live_2026"].fillna(False).astype(float)
    else:
        # At inference time on unseen candidates, predict calibrated to live rating strictness
        out["is_live_calibration"] = 1.0

    genres_list = [_canonicalize_genres(_to_list(v)) for v in _col_series(df, "genres", [])]
    keywords_list = [_to_list(v) for v in _col_series(df, "keywords", [])]
    directors_list = [_to_list(v) for v in _col_series(df, "directors", [])]
    writers_list = [_to_list(v) for v in _col_series(df, "writers", [])]
    dops_list = [_to_list(v) for v in _col_series(df, "cinematographers", [])]
    composers_list = [_to_list(v) for v in _col_series(df, "composers", [])]
    cast_list = [_to_list(v)[:8] for v in _col_series(df, "top_cast", [])]
    studios_list = [_to_list(v) for v in _col_series(df, "production_companies", [])]
    countries_list = [_to_list(v) for v in _col_series(df, "production_countries", [])]
    langs = [str(v or "").strip().lower() for v in _col_series(df, "original_language", "")]
    overviews = [str(v or "") for v in _col_series(df, "overview", "")]

    out["num_genres"] = [float(len(g)) for g in genres_list]
    out["num_keywords"] = [float(len(k)) for k in keywords_list]
    out["overview_len"] = [float(len(o)) for o in overviews]

    if probe_scores is not None and probe_scores.shape == (n, len(PROBE_COLS)):
        for j, p_col in enumerate(PROBE_COLS):
            out[p_col] = probe_scores[:, j].astype(float)
    else:
        for p_col in PROBE_COLS:
            out[p_col] = 0.0

    for g in TMDB_MOVIE_GENRES:
        col = f"genre_{g.lower().replace(' ', '_')}"
        out[col] = [1.0 if g in row_g else 0.0 for row_g in genres_list]

    top_lang_set = set(TOP_LANGUAGES)
    for lang in TOP_LANGUAGES:
        out[f"lang_{lang}"] = [1.0 if l == lang else 0.0 for l in langs]
    out["lang_other"] = [1.0 if (l and l not in top_lang_set) else 0.0 for l in langs]

    top_country_set = set(TOP_COUNTRIES)
    for c in TOP_COUNTRIES:
        out[f"country_{c}"] = [1.0 if c in row_c else 0.0 for row_c in countries_list]
    out["country_other"] = [
        1.0 if any(c not in top_country_set for c in row_c) else 0.0 for row_c in countries_list
    ]

    # Keep list columns for leak-free target encoding inside Pipeline
    out["directors"] = directors_list
    out["cinematographers"] = dops_list
    out["composers"] = composers_list
    out["writers"] = writers_list
    out["top_cast"] = cast_list
    out["production_companies"] = studios_list
    out["keywords"] = keywords_list
    return out


def build_feature_matrix_df(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    reception_embeddings: np.ndarray | None = None,
    probe_scores: np.ndarray | None = None,
    settings: Settings | None = None,
    include_cf: bool = True,
) -> pd.DataFrame:
    """Combine tabular features, probes, plot/reception embeddings, and MovieLens CF features."""
    tab_df = build_tabular_dataframe(df, probe_scores=probe_scores)
    emb_cols = [f"emb_{i}" for i in range(embeddings.shape[1])]
    emb_df = pd.DataFrame(embeddings, columns=emb_cols, index=df.index)

    rec_arr = reception_embeddings if reception_embeddings is not None else embeddings
    rec_cols = [f"rec_emb_{i}" for i in range(rec_arr.shape[1])]
    rec_df = pd.DataFrame(rec_arr, columns=rec_cols, index=df.index)

    parts = [tab_df, emb_df, rec_df]
    if include_cf:
        cf_meta, cf_mat = attach_cf_features_to_df(df, settings=settings)
        for col in cf_meta.columns:
            tab_df[col] = cf_meta[col].to_numpy()
        cf_cols = [f"cf_{i}" for i in range(cf_mat.shape[1])]
        parts.append(pd.DataFrame(cf_mat, columns=cf_cols, index=df.index))
    else:
        tab_df["cf_missing"] = 1.0
        tab_df["cf_ml_mean"] = np.nan
        tab_df["cf_ml_log_votes"] = 0.0
        tab_df["cf_ml_bias"] = 0.0
        cf_cols = [f"cf_{i}" for i in range(64)]
        parts.append(pd.DataFrame(np.zeros((len(df), 64), dtype=np.float32), columns=cf_cols, index=df.index))

    return pd.concat(parts, axis=1)


class SmoothedTargetEncoder(BaseEstimator, TransformerMixin):
    """Leak-free smoothed target encoder for multi-label list columns with internal cross-fitting."""

    def __init__(
        self,
        col: str = "directors",
        m: float = 5.0,
        cv: int = 5,
        random_state: int = 42,
    ) -> None:
        self.col = col
        self.m = m
        self.cv = cv
        self.random_state = random_state

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any) -> "SmoothedTargetEncoder":
        y_arr = np.asarray(y, dtype=np.float64)
        self.global_mean_ = float(np.mean(y_arr))
        sums: dict[str, float] = {}
        counts: dict[str, int] = {}

        if isinstance(X, pd.DataFrame):
            series = X[self.col] if self.col in X.columns else X.iloc[:, 0]
        else:
            series = pd.Series(X[:, 0] if np.ndim(X) == 2 else X)

        for items, target in zip(series, y_arr):
            for token in _to_list(items):
                sums[token] = sums.get(token, 0.0) + target
                counts[token] = counts.get(token, 0) + 1

        self.encoding_: dict[str, float] = {
            token: (sums[token] + self.m * self.global_mean_) / (counts[token] + self.m)
            for token in sums
        }
        self.feature_name_ = f"te_{self.col}"
        return self

    def fit_transform(
        self, X: pd.DataFrame | np.ndarray, y: Any = None, **fit_params: Any
    ) -> np.ndarray:
        """Fit on all rows for later transform, while returning out-of-fold encodings for X."""
        if y is None:
            return self.transform(X)
        self.fit(X, y)
        y_arr = np.asarray(y, dtype=np.float64)
        n = len(y_arr)
        if self.cv < 2 or n < self.cv * 2:
            return self.transform(X)

        out = np.empty((n, 1), dtype=np.float64)
        kf = KFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        X_reset = X.reset_index(drop=True) if isinstance(X, pd.DataFrame) else X
        for tr_idx, val_idx in kf.split(np.arange(n)):
            enc = SmoothedTargetEncoder(
                col=self.col, m=self.m, cv=0, random_state=self.random_state
            )
            X_tr = X_reset.iloc[tr_idx] if isinstance(X_reset, pd.DataFrame) else X_reset[tr_idx]
            X_va = X_reset.iloc[val_idx] if isinstance(X_reset, pd.DataFrame) else X_reset[val_idx]
            enc.fit(X_tr, y_arr[tr_idx])
            out[val_idx] = enc.transform(X_va)
        return out

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            series = X[self.col] if self.col in X.columns else X.iloc[:, 0]
        else:
            series = pd.Series(X[:, 0] if np.ndim(X) == 2 else X)

        vals = np.empty((len(series), 1), dtype=np.float64)
        for i, items in enumerate(series):
            tokens = _to_list(items)
            if not tokens:
                vals[i, 0] = self.global_mean_
            else:
                encoded = [self.encoding_.get(t, self.global_mean_) for t in tokens]
                vals[i, 0] = float(np.mean(encoded))
        return vals

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array([f"te_{self.col}"])


class TasteKNNTransformer(BaseEstimator, TransformerMixin):
    """Leak-free kNN taste similarity features over plot+craft embeddings (LOO on train)."""

    def __init__(
        self,
        emb_dim: int = 384,
        k: int = 20,
        top_m: int = 3,
        power: float = 4.0,
        elite_threshold: float = 4.5,
        low_threshold: float = 2.5,
    ) -> None:
        self.emb_dim = emb_dim
        self.k = k
        self.top_m = top_m
        self.power = power
        self.elite_threshold = elite_threshold
        self.low_threshold = low_threshold

    def _extract_norm_emb(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        arr = X.to_numpy(dtype=np.float64) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float64)
        if arr.shape[1] > self.emb_dim:
            arr = arr[:, : self.emb_dim]
        return _normalize_rows(arr)

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any) -> "TasteKNNTransformer":
        self.E_train_ = self._extract_norm_emb(X)
        y_arr = np.asarray(y, dtype=np.float64)
        self.y_train_ = y_arr
        self.global_mean_ = float(np.mean(y_arr))
        n = len(y_arr)

        if float(np.max(y_arr)) <= 1.5:
            high_mask = y_arr >= 0.5
            low_mask = y_arr < 0.5
        else:
            high_mask = y_arr >= self.elite_threshold
            low_mask = y_arr <= self.low_threshold
            if int(high_mask.sum()) < 3:
                high_mask = y_arr >= float(np.quantile(y_arr, 0.75))
            if int(low_mask.sum()) < 3:
                low_mask = y_arr <= float(np.quantile(y_arr, 0.25))

        if not high_mask.any():
            high_mask = np.ones(n, dtype=bool)
        if not low_mask.any():
            low_mask = ~high_mask if (~high_mask).any() else np.ones(n, dtype=bool)

        self.high_mask_ = high_mask
        self.low_mask_ = low_mask
        return self

    def _compute_from_sims(self, sims: np.ndarray, is_loo: bool = False) -> np.ndarray:
        n, m = sims.shape
        if m == 0 or (is_loo and m <= 1):
            return np.column_stack(
                [
                    np.full(n, self.global_mean_, dtype=np.float64),
                    np.zeros((n, 3), dtype=np.float64),
                ]
            )

        k_eff = min(self.k, m - 1 if is_loo else m)
        top_idx = np.argpartition(-sims, kth=max(0, k_eff - 1), axis=1)[:, :k_eff]
        row_idx = np.arange(n)[:, None]
        top_s = sims[row_idx, top_idx]
        top_y = self.y_train_[top_idx]
        weights = np.where(np.isfinite(top_s) & (top_s > 0.0), top_s, 0.0) ** self.power
        w_sum = weights.sum(axis=1)
        safe_denom = np.where(w_sum > 1e-8, w_sum, 1.0)
        knn_rating = np.where(
            w_sum > 1e-8,
            (weights * top_y).sum(axis=1) / safe_denom,
            self.global_mean_,
        )

        hi_sims = sims[:, self.high_mask_]
        lo_sims = sims[:, self.low_mask_]
        mh = min(self.top_m, hi_sims.shape[1]) if hi_sims.shape[1] > 0 else 0
        ml = min(self.top_m, lo_sims.shape[1]) if lo_sims.shape[1] > 0 else 0

        if mh > 0:
            hi_sorted = np.sort(hi_sims, axis=1)[:, -mh:]
            hi_valid = np.where(np.isfinite(hi_sorted), hi_sorted, 0.0)
            denom_h = np.maximum(np.isfinite(hi_sorted).sum(axis=1), 1)
            elite_sim = hi_valid.sum(axis=1) / denom_h
        else:
            elite_sim = np.zeros(n, dtype=np.float64)

        if ml > 0:
            lo_sorted = np.sort(lo_sims, axis=1)[:, -ml:]
            lo_valid = np.where(np.isfinite(lo_sorted), lo_sorted, 0.0)
            denom_l = np.maximum(np.isfinite(lo_sorted).sum(axis=1), 1)
            low_sim = lo_valid.sum(axis=1) / denom_l
        else:
            low_sim = np.zeros(n, dtype=np.float64)

        sim_gap = elite_sim - low_sim
        return np.column_stack([knn_rating, elite_sim, low_sim, sim_gap])

    def fit_transform(
        self, X: pd.DataFrame | np.ndarray, y: Any = None, **fit_params: Any
    ) -> np.ndarray:
        if y is None:
            return self.transform(X)
        self.fit(X, y)
        sims = self.E_train_ @ self.E_train_.T
        np.fill_diagonal(sims, -np.inf)
        return self._compute_from_sims(sims, is_loo=True)

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        E = self._extract_norm_emb(X)
        sims = E @ self.E_train_.T
        return self._compute_from_sims(sims, is_loo=False)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array(
            [
                "taste_knn_rating",
                "taste_elite_sim",
                "taste_low_sim",
                "taste_sim_gap",
            ]
        )


def _normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    return arr / norms


def _normalize_vec(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else np.zeros_like(vec)


class TasteVectorTransformer(BaseEstimator, TransformerMixin):
    """Leak-free data-driven taste polarity & beloved-film cluster similarity transformer.

    Uses internal K-fold cross-fitting during `fit_transform` so `plot_dir_`, `rec_dir_`,
    and `cluster_centers_` never leak training labels into their own training rows.
    """

    def __init__(
        self,
        emb_dim: int = 384,
        n_clusters: int = 6,
        elite_threshold: float = 4.5,
        low_threshold: float = 2.5,
        cv: int = 5,
        random_seed: int = 42,
    ) -> None:
        self.emb_dim = emb_dim
        self.n_clusters = n_clusters
        self.elite_threshold = elite_threshold
        self.low_threshold = low_threshold
        self.cv = cv
        self.random_seed = random_seed

    def _split_embeddings(self, X: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = X.to_numpy(dtype=np.float64) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float64)
        e_plot = _normalize_rows(arr[:, : self.emb_dim])
        if arr.shape[1] >= 2 * self.emb_dim:
            e_rec = _normalize_rows(arr[:, self.emb_dim : 2 * self.emb_dim])
        else:
            e_rec = e_plot
        return e_plot, e_rec

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any) -> "TasteVectorTransformer":
        e_plot, e_rec = self._split_embeddings(X)
        y_arr = np.asarray(y, dtype=np.float64)
        n = len(y_arr)

        if float(np.max(y_arr)) <= 1.5:
            # Binary classification labels (0/1)
            high_mask = y_arr >= 0.5
            low_mask = y_arr < 0.5
        else:
            high_mask = y_arr >= self.elite_threshold
            low_mask = y_arr <= self.low_threshold
            if int(high_mask.sum()) < max(4, self.n_clusters):
                q_hi = float(np.quantile(y_arr, 0.75))
                high_mask = y_arr >= q_hi
            if int(low_mask.sum()) < 4:
                q_lo = float(np.quantile(y_arr, 0.25))
                low_mask = y_arr <= q_lo

        if not high_mask.any():
            high_mask = np.ones(n, dtype=bool)
        if not low_mask.any():
            low_mask = ~high_mask if (~high_mask).any() else np.ones(n, dtype=bool)

        self.plot_dir_ = _normalize_vec(e_plot[high_mask].mean(axis=0) - e_plot[low_mask].mean(axis=0))
        self.rec_dir_ = _normalize_vec(e_rec[high_mask].mean(axis=0) - e_rec[low_mask].mean(axis=0))

        e_combo_high = _normalize_rows(np.hstack([e_plot[high_mask], e_rec[high_mask]]))
        n_high = len(e_combo_high)
        k_eff = min(self.n_clusters, n_high)
        centers = np.zeros((self.n_clusters, 2 * self.emb_dim), dtype=np.float64)
        counts = np.zeros(self.n_clusters, dtype=int)

        if k_eff >= 2:
            km = KMeans(n_clusters=k_eff, random_state=self.random_seed, n_init=10)
            labels = km.fit_predict(e_combo_high)
            raw_centers = np.array([_normalize_vec(km.cluster_centers_[j]) for j in range(k_eff)])
            raw_counts = np.array([int((labels == j).sum()) for j in range(k_eff)])
            # Deterministic ordering by cluster size descending so fold clusters align consistently
            order = np.argsort(-raw_counts)
            for out_j, src_j in enumerate(order):
                centers[out_j] = raw_centers[src_j]
                counts[out_j] = raw_counts[src_j]
        elif k_eff == 1:
            centers[0] = _normalize_vec(e_combo_high.mean(axis=0))
            counts[0] = n_high

        self.cluster_centers_ = centers
        self.cluster_counts_ = counts
        self.n_active_clusters_ = k_eff
        return self

    def fit_transform(
        self, X: pd.DataFrame | np.ndarray, y: Any = None, **fit_params: Any
    ) -> np.ndarray:
        """Fit on all rows for test-time transform while returning leak-free OOF features for X."""
        if y is None:
            return self.transform(X)
        self.fit(X, y)
        y_arr = np.asarray(y, dtype=np.float64)
        n = len(y_arr)
        if self.cv < 2 or n < self.cv * 4:
            return self.transform(X)

        out = np.zeros((n, 2 + self.n_clusters), dtype=np.float64)
        kf = KFold(n_splits=self.cv, shuffle=True, random_state=self.random_seed)
        X_arr = X.to_numpy(dtype=np.float64) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float64)
        for tr_idx, val_idx in kf.split(np.arange(n)):
            sub = TasteVectorTransformer(
                emb_dim=self.emb_dim,
                n_clusters=self.n_clusters,
                elite_threshold=self.elite_threshold,
                low_threshold=self.low_threshold,
                cv=0,
                random_seed=self.random_seed,
            )
            sub.fit(X_arr[tr_idx], y_arr[tr_idx])
            fold_out = sub.transform(X_arr[val_idx])
            # Align fold cluster columns to full-fit cluster centers by cosine similarity
            if self.n_active_clusters_ >= 2 and sub.n_active_clusters_ >= 2:
                sim_mat = sub.cluster_centers_ @ self.cluster_centers_.T
                aligned = np.zeros_like(fold_out[:, 2:])
                used: set[int] = set()
                for target_c in range(self.n_clusters):
                    order_src = np.argsort(-sim_mat[:, target_c])
                    pick = next((int(s) for s in order_src if int(s) not in used), target_c)
                    used.add(pick)
                    aligned[:, target_c] = fold_out[:, 2 + pick]
                fold_out = np.hstack([fold_out[:, :2], aligned])
            out[val_idx] = fold_out
        return out

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        e_plot, e_rec = self._split_embeddings(X)
        e_combo = _normalize_rows(np.hstack([e_plot, e_rec]))
        plot_pol = (e_plot @ self.plot_dir_).reshape(-1, 1)
        rec_pol = (e_rec @ self.rec_dir_).reshape(-1, 1)
        clust_sims = e_combo @ self.cluster_centers_.T
        return np.hstack([plot_pol, rec_pol, clust_sims])

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array(
            [
                "taste_plot_polarity",
                "taste_rec_polarity",
                *[f"taste_cluster_{i}" for i in range(self.n_clusters)],
            ]
        )


class CollaborativeTasteTransformer(BaseEstimator, TransformerMixin):
    """Leak-free MovieLens 32M collaborative user-factor Ridge + LOO kNN features."""

    def __init__(
        self,
        cf_dim: int = 64,
        k: int = 20,
        top_m: int = 3,
        power: float = 3.0,
        alpha: float = 150.0,
        cv: int = 5,
        random_state: int = 42,
        elite_threshold: float = 4.5,
        low_threshold: float = 2.5,
    ) -> None:
        self.cf_dim = cf_dim
        self.k = k
        self.top_m = top_m
        self.power = power
        self.alpha = alpha
        self.cv = cv
        self.random_state = random_state
        self.elite_threshold = elite_threshold
        self.low_threshold = low_threshold

    def _split_cf(self, X: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = X.to_numpy(dtype=np.float64) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float64)
        if arr.shape[1] > self.cf_dim:
            arr = arr[:, : self.cf_dim]
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        has_cf = norms[:, 0] > 1e-8
        safe_norms = np.where(norms > 1e-8, norms, 1.0)
        normed = np.where(norms > 1e-8, arr / safe_norms, 0.0)
        return arr, normed, has_cf

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any) -> "CollaborativeTasteTransformer":
        arr, normed, has_cf = self._split_cf(X)
        y_arr = np.asarray(y, dtype=np.float64)
        self.global_mean_ = float(np.mean(y_arr))
        self.E_cf_ = normed[has_cf]
        self.y_cf_ = y_arr[has_cf]

        if len(self.y_cf_) > 0:
            if float(np.max(y_arr)) <= 1.5:
                hi = self.y_cf_ >= 0.5
                lo = self.y_cf_ < 0.5
            else:
                hi = self.y_cf_ >= self.elite_threshold
                lo = self.y_cf_ <= self.low_threshold
                if int(hi.sum()) < 3:
                    hi = self.y_cf_ >= float(np.quantile(self.y_cf_, 0.75))
                if int(lo.sum()) < 3:
                    lo = self.y_cf_ <= float(np.quantile(self.y_cf_, 0.25))
            self.hi_mask_ = hi
            self.lo_mask_ = lo
        else:
            self.hi_mask_ = np.zeros(0, dtype=bool)
            self.lo_mask_ = np.zeros(0, dtype=bool)

        if int(has_cf.sum()) >= 10:
            # Fit Ridge on unit-norm CF vectors to avoid popularity-norm leakage
            self.ridge_ = Ridge(alpha=self.alpha).fit(normed[has_cf], y_arr[has_cf] - self.global_mean_)
        else:
            self.ridge_ = None
        return self

    def _compute_knn_and_sims(
        self, normed: np.ndarray, has_cf: np.ndarray, is_loo: bool = False
    ) -> np.ndarray:
        n = len(normed)
        m = len(self.E_cf_)
        if m == 0 or (is_loo and m <= 1):
            return np.column_stack(
                [np.full(n, self.global_mean_, dtype=np.float64), np.zeros((n, 3), dtype=np.float64)]
            )

        sims = normed @ self.E_cf_.T
        if is_loo:
            cf_rows = np.where(has_cf)[0]
            for j, row_i in enumerate(cf_rows):
                sims[row_i, j] = -np.inf

        k_eff = min(self.k, m - 1 if is_loo else m)
        top_idx = np.argpartition(-sims, kth=max(0, k_eff - 1), axis=1)[:, :k_eff]
        row_idx = np.arange(n)[:, None]
        top_s = sims[row_idx, top_idx]
        top_y = self.y_cf_[top_idx]
        weights = np.where(np.isfinite(top_s) & (top_s > 0.0), top_s, 0.0) ** self.power
        w_sum = weights.sum(axis=1)
        safe_denom = np.where(w_sum > 1e-8, w_sum, 1.0)
        knn_rating = np.where(
            has_cf & (w_sum > 1e-8),
            (weights * top_y).sum(axis=1) / safe_denom,
            self.global_mean_,
        )

        hi_s = sims[:, self.hi_mask_] if self.hi_mask_.any() else np.zeros((n, 0))
        lo_s = sims[:, self.lo_mask_] if self.lo_mask_.any() else np.zeros((n, 0))
        mh = min(self.top_m, hi_s.shape[1]) if hi_s.shape[1] > 0 else 0
        ml = min(self.top_m, lo_s.shape[1]) if lo_s.shape[1] > 0 else 0

        if mh > 0:
            hi_sorted = np.sort(hi_s, axis=1)[:, -mh:]
            hi_valid = np.where(np.isfinite(hi_sorted), hi_sorted, 0.0)
            hi_denom = np.maximum(np.isfinite(hi_sorted).sum(axis=1), 1)
            elite_sim = np.where(has_cf, hi_valid.sum(axis=1) / hi_denom, 0.0)
        else:
            elite_sim = np.zeros(n, dtype=np.float64)

        if ml > 0:
            lo_sorted = np.sort(lo_s, axis=1)[:, -ml:]
            lo_valid = np.where(np.isfinite(lo_sorted), lo_sorted, 0.0)
            lo_denom = np.maximum(np.isfinite(lo_sorted).sum(axis=1), 1)
            low_sim = np.where(has_cf, lo_valid.sum(axis=1) / lo_denom, 0.0)
        else:
            low_sim = np.zeros(n, dtype=np.float64)

        return np.column_stack([knn_rating, elite_sim, low_sim, elite_sim - low_sim])

    def fit_transform(
        self, X: pd.DataFrame | np.ndarray, y: Any = None, **fit_params: Any
    ) -> np.ndarray:
        if y is None:
            return self.transform(X)
        self.fit(X, y)
        _, normed, has_cf = self._split_cf(X)
        y_arr = np.asarray(y, dtype=np.float64)
        knn_feats = self._compute_knn_and_sims(normed, has_cf, is_loo=True)

        ridge_pred = np.full(len(y_arr), self.global_mean_, dtype=np.float64)
        if self.cv >= 2 and len(y_arr) >= self.cv * 2 and int(has_cf.sum()) >= 15:
            kf = KFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
            for tr, va in kf.split(np.arange(len(y_arr))):
                tr_cf = tr[has_cf[tr]]
                va_cf = va[has_cf[va]]
                if len(tr_cf) >= 10 and len(va_cf) > 0:
                    m_tr = float(np.mean(y_arr[tr]))
                    r = Ridge(alpha=self.alpha).fit(normed[tr_cf], y_arr[tr_cf] - m_tr)
                    ridge_pred[va_cf] = m_tr + r.predict(normed[va_cf])
        return np.column_stack([ridge_pred, knn_feats])

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        _, normed, has_cf = self._split_cf(X)
        knn_feats = self._compute_knn_and_sims(normed, has_cf, is_loo=False)
        ridge_pred = np.full(len(normed), self.global_mean_, dtype=np.float64)
        if self.ridge_ is not None and has_cf.any():
            ridge_pred[has_cf] = self.global_mean_ + self.ridge_.predict(normed[has_cf])
        return np.column_stack([ridge_pred, knn_feats])

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array(
            [
                "cf_ridge_pred",
                "cf_knn_rating",
                "cf_elite_sim",
                "cf_low_sim",
                "cf_sim_gap",
            ]
        )


def make_preprocessor(
    emb_dim: int = 384,
    pca_dim: int = 0,
    rec_pca_dim: int = 0,
    random_seed: int = 42,
    include_probes: bool = False,
    include_taste_vectors: bool = True,
    include_taste_knn: bool = True,
    include_cf: bool = True,
    cf_dim: int = 64,
    cf_alpha: float = 15.0,
    knn_k: int = 20,
    knn_power: float = 4.0,
    n_taste_clusters: int = 6,
) -> ColumnTransformer:
    """Create the unified ColumnTransformer shared across films and TV series."""
    emb_cols = [f"emb_{i}" for i in range(emb_dim)]
    rec_cols = [f"rec_emb_{i}" for i in range(emb_dim)]
    cf_cols = [f"cf_{i}" for i in range(cf_dim)]
    cat_cols = get_categorical_cols()
    num_cols = NUMERIC_COLS + PROBE_COLS if include_probes else list(NUMERIC_COLS)

    transformers: list[tuple[str, Any, list[str]]] = []
    if pca_dim > 0:
        transformers.append(
            (
                "emb",
                Pipeline(
                    [
                        ("pca", PCA(n_components=pca_dim, random_state=random_seed)),
                        ("scale", StandardScaler()),
                    ]
                ),
                emb_cols,
            )
        )
    if rec_pca_dim > 0:
        transformers.append(
            (
                "rec_emb",
                Pipeline(
                    [
                        ("pca", PCA(n_components=rec_pca_dim, random_state=random_seed)),
                        ("scale", StandardScaler()),
                    ]
                ),
                rec_cols,
            )
        )
    if include_taste_knn:
        transformers.append(
            (
                "knn",
                Pipeline(
                    [
                        ("knn", TasteKNNTransformer(emb_dim=emb_dim, k=knn_k, power=knn_power)),
                        ("scale", StandardScaler()),
                    ]
                ),
                emb_cols,
            )
        )
    if include_cf:
        transformers.append(
            (
                "cf",
                Pipeline(
                    [
                        (
                            "cf",
                            CollaborativeTasteTransformer(
                                cf_dim=cf_dim,
                                alpha=cf_alpha,
                                random_state=random_seed,
                            ),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                cf_cols,
            )
        )

    def _te_pipe(col: str, m: float) -> Pipeline:
        return Pipeline(
            [
                ("enc", SmoothedTargetEncoder(col=col, m=m, cv=5, random_state=random_seed)),
                ("scale", StandardScaler()),
            ]
        )

    transformers.extend(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            ("cat", "passthrough", cat_cols),
            ("te_dir", _te_pipe("directors", 5.0), ["directors"]),
            ("te_dop", _te_pipe("cinematographers", 3.0), ["cinematographers"]),
            ("te_comp", _te_pipe("composers", 3.0), ["composers"]),
            ("te_writ", _te_pipe("writers", 4.0), ["writers"]),
            ("te_cast", _te_pipe("top_cast", 4.0), ["top_cast"]),
            ("te_studio", _te_pipe("production_companies", 5.0), ["production_companies"]),
            ("te_kw", _te_pipe("keywords", 10.0), ["keywords"]),
        ]
    )

    if include_taste_vectors:
        transformers.append(
            (
                "taste_vec",
                Pipeline(
                    [
                        (
                            "tv",
                            TasteVectorTransformer(
                                emb_dim=emb_dim,
                                n_clusters=n_taste_clusters,
                                random_seed=random_seed,
                            ),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                emb_cols + rec_cols,
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return human-readable feature names matching the ColumnTransformer output."""
    names: list[str] = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "emb":
            n_comp = trans.named_steps["pca"].n_components_
            names.extend([f"emb_pca_{i}" for i in range(n_comp)])
        elif name == "rec_emb":
            n_comp = trans.named_steps["pca"].n_components_
            names.extend([f"rec_pca_{i}" for i in range(n_comp)])
        elif name == "knn":
            names.extend(trans.named_steps["knn"].get_feature_names_out().tolist())
        elif name == "cf":
            names.extend(trans.named_steps["cf"].get_feature_names_out().tolist())
        elif name == "num":
            names.extend(list(cols))
        elif name == "cat":
            names.extend(list(cols))
        elif name in {"te_dir", "te_dop", "te_comp", "te_writ", "te_cast", "te_studio", "te_kw"}:
            names.append(name)
        elif name == "taste_vec":
            names.extend(trans.named_steps["tv"].get_feature_names_out().tolist())
    return names


def run_features(settings: Settings | None = None, force_embeddings: bool = False) -> dict[str, Any]:
    """Compute and cache plot embeddings and validate feature pipeline."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()

    ratings_path = cfg.data_dir / "tmdb_enriched.parquet"
    watchlist_path = cfg.data_dir / "tmdb_watchlist.parquet"
    if not ratings_path.exists() or not watchlist_path.exists():
        raise FileNotFoundError("Run enrich before features.")

    ratings_df = pd.read_parquet(ratings_path)
    watchlist_df = pd.read_parquet(watchlist_path)

    emb_r = compute_or_load_embeddings(
        ratings_df,
        cfg.data_dir / "embeddings_ratings.npy",
        settings=cfg,
        force=force_embeddings,
        text_mode="plot",
    )
    emb_w = compute_or_load_embeddings(
        watchlist_df,
        cfg.data_dir / "embeddings_watchlist.npy",
        settings=cfg,
        force=force_embeddings,
        text_mode="plot",
    )

    X_ratings = build_feature_matrix_df(ratings_df, emb_r, settings=cfg)
    pre = make_preprocessor(
        emb_dim=emb_r.shape[1], random_seed=cfg.random_seed
    )
    X_trans = pre.fit_transform(X_ratings, ratings_df["Rating"].values)
    if np.isnan(X_trans).any():
        raise ValueError("NaNs detected in transformed feature matrix.")

    cf_pct = round(100.0 * float((X_ratings["cf_missing"] == 0).mean()), 1)
    return {
        "ratings_shape": emb_r.shape,
        "watchlist_shape": emb_w.shape,
        "transformed_shape": X_trans.shape,
        "cf_coverage_pct": cf_pct,
    }
