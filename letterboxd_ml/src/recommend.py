"""Watchlist scoring and TMDB Movie + TV Series discovery & recommendation."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from scipy.special import logit

from src.cf_movielens import retrieve_cf_candidate_tmdb_ids
from src.config import Settings, get_mode_paths, get_settings
from src.enrich_external import (
    attach_external_features_to_df,
    ensure_imdb_ratings,
    fetch_omdb_batch,
    fetch_wikipedia_reception_batch,
)
from src.enrich_tmdb import TMDBClient, hydrate_tmdb_details
from src.features import (
    _get_sentence_transformer,
    build_feature_matrix_df,
    build_semantic_text,
    compute_or_load_dual_embeddings,
    compute_or_load_embeddings,
    get_active_probe_labels,
    get_transformed_feature_names,
)
from src.feedback import hidden_ids, load_dismissed_records
from src.ingest import normalize_title

_FRIENDLY_LABELS: dict[str, str] = {
    "vote_average": "High TMDB Consensus",
    "bayesian_tmdb_score": "Strong TMDB Bayesian",
    "imdb_rating": "High IMDb Rating",
    "bayesian_imdb_score": "Strong IMDb Consensus",
    "log_imdb_votes": "Broad IMDb Reach",
    "rt_tomatometer": "Rotten Tomatoes Acclaim",
    "metacritic_score": "Metacritic Acclaim",
    "consensus_mean": "Multi-Platform Consensus",
    "consensus_min": "Universal Quality Floor",
    "consensus_std": "Cross-Platform Contrast",
    "critic_vs_crowd_gap": "Critics > Crowd",
    "rt_vs_mc_gap": "Broad RT Appeal",
    "imdb_vs_tmdb_gap": "IMDb > TMDB",
    "oscar_wins": "Oscar Winner",
    "oscar_noms": "Oscar Nominated",
    "log_award_wins": "Award Pedigree",
    "log_award_noms": "Awards Recognition",
    "log_vote_count": "Broad Audience Reach",
    "log_popularity": "High Popularity",
    "runtime_min": "Runtime Fit",
    "runtime_media_norm": "Format Runtime Fit",
    "vote_average_media_norm": "TMDB Media-Adjusted",
    "imdb_rating_media_norm": "IMDb Media-Adjusted",
    "release_year": "Modern Release",
    "num_genres": "Multi-Genre Appeal",
    "is_tv_format": "TV Series Format",
    "is_live_calibration": "Recent Watch Calibration",
    "imdb_missing": "Missing IMDb Score",
    "rt_missing": "Missing Rotten Tomatoes",
    "mc_missing": "Missing Metacritic",
    "reception_missing": "Missing Critic Reception",
    "te_dir": "Director Affinity",
    "te_dop": "Cinematographer Affinity",
    "te_comp": "Composer Affinity",
    "te_writ": "Writer Affinity",
    "te_cast": "Cast Affinity",
    "te_studio": "Studio Affinity",
    "te_kw": "Theme/Keyword Affinity",
    "taste_knn_rating": "Similar Rated Films",
    "taste_elite_sim": "Matches 4.5★+ Favorites",
    "taste_low_sim": "Resembles Lower-Rated",
    "taste_sim_gap": "Favorite vs. Dislike Fit",
    "cf_ridge_pred": "MovieLens CF Taste Match",
    "cf_knn_rating": "MovieLens Similar Films",
    "cf_elite_sim": "MovieLens Favorite Match",
    "cf_low_sim": "MovieLens Dislike Match",
    "cf_sim_gap": "MovieLens Taste Fit",
    "cf_ml_mean": "MovieLens Crowd Score",
    "cf_ml_log_votes": "MovieLens Popularity",
    "cf_ml_bias": "MovieLens Quality Bias",
    "cf_missing": "Outside MovieLens",
    "vibe_cinematography": "Cinematography Praise",
    "vibe_score_sound": "Musical Score Praise",
    "vibe_storytelling": "Storytelling Praise",
    "vibe_gloomy_bleak": "Gloomy/Bleak Atmosphere",
    "vibe_slowburn_tension": "Slow-Burn Tension",
    "vibe_philosophical_art": "Philosophical/Arthouse",
    "vibe_visceral_gritty": "Gritty/Visceral Tone",
    "vibe_campy_formulaic": "Mainstream Style",
    "taste_plot_polarity": "Taste Polarity (Plot/Craft)",
    "taste_rec_polarity": "Taste Polarity (Reception)",
}

_DISMISSAL_CACHE: dict[str, Any] = {}


def build_driver_labels(settings: Settings | None = None, mode: str = "standard") -> dict[str, str]:
    """Build feature->label map incorporating custom probe names and learned clusters."""
    cfg = settings or get_settings()
    labels = dict(_FRIENDLY_LABELS)
    labels.update(get_active_probe_labels(cfg))
    clusters_path = Path(get_mode_paths(cfg, mode)["clusters"])
    if not clusters_path.exists() and mode != "datadriven":
        clusters_path = Path(get_mode_paths(cfg, "datadriven")["clusters"])
    if clusters_path.exists():
        try:
            cdata = json.loads(clusters_path.read_text(encoding="utf-8"))
            for cl in cdata.get("clusters", []):
                labels[str(cl["feature"])] = str(cl["label"])
        except Exception:
            pass
    return labels


def _humanize_feature(name: str, custom_labels: dict[str, str] | None = None) -> str:
    if custom_labels and name in custom_labels:
        return custom_labels[name]
    if name in _FRIENDLY_LABELS:
        return _FRIENDLY_LABELS[name]
    if name.startswith("genre_"):
        return name.removeprefix("genre_").replace("_", " ").title()
    if name.startswith("lang_"):
        return f"Lang:{name.removeprefix('lang_').upper()}"
    if name.startswith("country_"):
        return f"Country:{name.removeprefix('country_')}"
    if name.startswith("emb_pca_"):
        return "Semantic Vibe Match"
    if name.startswith("rec_pca_"):
        return "Critic Reception Match"
    if name.startswith("taste_cluster_"):
        return f"Taste Cluster {name.removeprefix('taste_cluster_')}"
    return name


def compute_ensemble_contributions(
    reg_model: Any,
    X_df: pd.DataFrame,
) -> tuple[list[str], np.ndarray] | None:
    """Compute per-row feature contributions blending linear + LightGBM TreeSHAP components."""
    is_blend = hasattr(reg_model, "reg_a_") and hasattr(reg_model, "reg_b_")
    lin_pipe = reg_model.reg_a_ if is_blend else reg_model
    weight_a = float(getattr(reg_model, "weight_a", 1.0)) if is_blend else 1.0

    lin_names: list[str] | None = None
    lin_contribs: np.ndarray | None = None
    if hasattr(lin_pipe, "named_steps"):
        prep_a = lin_pipe.named_steps.get("prep")
        est_a = lin_pipe.named_steps.get("model")
        if prep_a is not None and est_a is not None and hasattr(est_a, "coef_"):
            X_a = np.asarray(prep_a.transform(X_df), dtype=float)
            coefs = np.asarray(est_a.coef_, dtype=float).ravel()
            lin_names = get_transformed_feature_names(prep_a)
            lin_contribs = X_a * coefs

    tree_names: list[str] | None = None
    tree_contribs: np.ndarray | None = None
    if is_blend and (1.0 - weight_a) > 1e-4:
        tree_pipe = reg_model.reg_b_
        if hasattr(tree_pipe, "named_steps"):
            prep_b = tree_pipe.named_steps.get("prep")
            est_b = tree_pipe.named_steps.get("model")
            if prep_b is not None and est_b is not None:
                try:
                    X_b = np.asarray(prep_b.transform(X_df), dtype=float)
                    shap_raw = np.asarray(est_b.predict(X_b, pred_contrib=True), dtype=float)
                    if shap_raw.ndim == 2 and shap_raw.shape[1] >= 2:
                        tree_names = get_transformed_feature_names(prep_b)
                        tree_contribs = shap_raw[:, :-1]  # drop bias term
                except Exception:
                    tree_contribs = None

    if lin_contribs is None and tree_contribs is None:
        return None
    if lin_contribs is not None and tree_contribs is None:
        return lin_names or [], lin_contribs
    if tree_contribs is not None and lin_contribs is None:
        return tree_names or [], tree_contribs

    assert lin_names is not None and tree_names is not None
    assert lin_contribs is not None and tree_contribs is not None
    if lin_names == tree_names and lin_contribs.shape == tree_contribs.shape:
        return lin_names, weight_a * lin_contribs + (1.0 - weight_a) * tree_contribs

    # Merge by feature name if preprocessors differ
    all_names = list(dict.fromkeys(lin_names + tree_names))
    name_to_idx = {n: i for i, n in enumerate(all_names)}
    merged = np.zeros((len(X_df), len(all_names)), dtype=float)
    for j, n in enumerate(lin_names):
        merged[:, name_to_idx[n]] += weight_a * lin_contribs[:, j]
    for j, n in enumerate(tree_names):
        merged[:, name_to_idx[n]] += (1.0 - weight_a) * tree_contribs[:, j]
    return all_names, merged


def _explain_rows(
    reg_model: Any,
    X_df: pd.DataFrame,
    top_n: int = 3,
    custom_labels: dict[str, str] | None = None,
) -> list[str]:
    """Generate concise human-readable positive drivers for each scored item."""
    res = compute_ensemble_contributions(reg_model, X_df)
    if res is None:
        return ["Composite Taste Match"] * len(X_df)
    names, contribs = res

    drivers: list[str] = []
    for row_contrib in contribs:
        grouped: dict[str, float] = {}
        for raw_name, val in zip(names, row_contrib):
            if raw_name.endswith("_missing") or raw_name == "is_live_calibration":
                continue
            label = _humanize_feature(raw_name, custom_labels=custom_labels)
            grouped[label] = grouped.get(label, 0.0) + float(val)
        pos_sorted = sorted(
            ((lbl, v) for lbl, v in grouped.items() if v > 1e-4),
            key=lambda x: -x[1],
        )
        tags = [f"+{lbl}" for lbl, _ in pos_sorted[:top_n]]
        drivers.append(", ".join(tags) if tags else "+Balanced Match")
    return drivers


def _zscore(arr: np.ndarray) -> np.ndarray:
    std = float(np.std(arr))
    if std < 1e-8:
        return np.zeros_like(arr)
    return (arr - float(np.mean(arr))) / std


def _load_ranking_meta(cfg: Settings | None, mode: str) -> tuple[float, dict[str, float] | None]:
    if cfg is None:
        return 0.5, None
    meta_path = Path(get_mode_paths(cfg, mode)["metadata"])
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            w = float(meta["ranking_weight_reg"]) if meta.get("ranking_weight_reg") is not None else 0.5
            ref = meta.get("score_reference")
            if isinstance(ref, dict) and all(k in ref for k in ("pred_mean", "pred_std", "logit_mean", "logit_std")):
                return w, {k: float(ref[k]) for k in ("pred_mean", "pred_std", "logit_mean", "logit_std")}
            return w, None
        except Exception:
            pass
    return 0.5, None


def _load_ranking_weight(cfg: Settings | None, mode: str) -> float:
    w, _ = _load_ranking_meta(cfg, mode)
    return w


def _normalize_with_ref(
    arr: np.ndarray,
    ref_mean: float | None,
    ref_std: float | None,
) -> np.ndarray:
    """Normalize using training reference stats when available; fall back to batch z-score."""
    if ref_mean is not None and ref_std is not None and ref_std > 1e-8:
        return (arr - ref_mean) / ref_std
    return _zscore(arr)


def compute_tv_percentiles(
    composite_scores: np.ndarray | pd.Series,
    cfg: Settings | None,
    mode: str = "standard",
) -> np.ndarray:
    """Map TV composite scores onto percentiles against the full saved TV candidate distribution."""
    scores = np.asarray(composite_scores, dtype=float)
    if len(scores) == 0:
        return np.zeros(0, dtype=float)
    if cfg is not None:
        rec_dir = Path(get_mode_paths(cfg, mode)["rec_dir"])
        ref_path = rec_dir / "tv_score_ref.json"
        if ref_path.exists():
            try:
                ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
                ref_vals = np.asarray(ref_data.get("quantiles", []), dtype=float)
                if len(ref_vals) >= 10:
                    ranks = np.searchsorted(ref_vals, scores, side="right") / float(len(ref_vals))
                    return np.round(np.clip(ranks * 100.0, 0.0, 100.0), 1)
            except Exception:
                pass
    s = pd.Series(scores)
    return np.round(s.rank(pct=True, method="average").to_numpy(dtype=float) * 100.0, 1)


def _compute_dismissal_penalties(
    cand_embeddings: np.ndarray,
    settings: Settings | None,
) -> np.ndarray:
    """Compute smooth similarity/classifier penalty from 'not_my_taste' dismissed titles (cached)."""
    n = len(cand_embeddings)
    if n == 0 or settings is None:
        return np.zeros(n, dtype=float)

    fb_path = settings.data_dir / "feedback.csv"
    dm_path = settings.data_dir / "dismissed_meta.jsonl"
    enr_path = settings.data_dir / "tmdb_enriched.parquet"
    emb_path = settings.data_dir / "embeddings_ratings.npy"
    sig = (
        str(settings.data_dir),
        fb_path.stat().st_mtime_ns if fb_path.exists() else 0,
        dm_path.stat().st_mtime_ns if dm_path.exists() else 0,
        enr_path.stat().st_mtime_ns if enr_path.exists() else 0,
    )
    cached = _DISMISSAL_CACHE.get(str(settings.data_dir))
    if not cached or cached.get("sig") != sig:
        dis_df = load_dismissed_records(settings, only_negative=True)
        if dis_df.empty:
            cached = {"sig": sig, "dis_emb": None, "clf": None}
        else:
            texts = [build_semantic_text(row) for _, row in dis_df.iterrows()]
            st = _get_sentence_transformer(settings.embedding_model)
            dis_emb = np.asarray(
                st.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False),
                dtype=np.float32,
            )
            clf = None
            if len(dis_emb) >= 5 and enr_path.exists() and emb_path.exists():
                from sklearn.linear_model import LogisticRegression

                r_df = pd.read_parquet(enr_path)
                r_emb = np.load(emb_path).astype(np.float32)
                loved_mask = (r_df["Rating"] >= 4.0).to_numpy()
                if loved_mask.sum() >= 5 and len(r_emb) == len(r_df):
                    X_dis = np.vstack([dis_emb, r_emb[loved_mask]])
                    y_dis = np.concatenate([np.ones(len(dis_emb)), np.zeros(int(loved_mask.sum()))])
                    clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000).fit(X_dis, y_dis)
            cached = {"sig": sig, "dis_emb": dis_emb, "clf": clf}
        _DISMISSAL_CACHE[str(settings.data_dir)] = cached

    dis_emb = cached.get("dis_emb")
    if dis_emb is None or len(dis_emb) == 0:
        return np.zeros(n, dtype=float)

    cand_norm = cand_embeddings.astype(np.float32)
    c_norms = np.linalg.norm(cand_norm, axis=1, keepdims=True)
    cand_norm = np.where(c_norms > 1e-8, cand_norm / np.where(c_norms > 1e-8, c_norms, 1.0), 0.0)

    sims = cand_norm @ dis_emb.T
    max_sim = sims.max(axis=1)
    penalties = 1.5 * np.maximum(0.0, max_sim - 0.72)

    clf = cached.get("clf")
    if clf is not None:
        p_dis = clf.predict_proba(cand_norm)[:, 1]
        penalties = penalties + 0.4 * np.maximum(0.0, p_dis - 0.5)

    return penalties.astype(float)


def _score_candidates(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    reg_model: Any,
    clf_model: Any,
    reception_embeddings: np.ndarray | None = None,
    probe_scores: np.ndarray | None = None,
    custom_labels: dict[str, str] | None = None,
    settings: Settings | None = None,
    mode: str = "standard",
) -> pd.DataFrame:
    X_df = build_feature_matrix_df(
        df,
        embeddings,
        reception_embeddings=reception_embeddings,
        probe_scores=probe_scores,
        settings=settings,
    )
    pred_rating = np.clip(reg_model.predict(X_df), 0.5, 5.0)
    p_elite = np.clip(clf_model.predict_proba(X_df)[:, 1], 1e-4, 1.0 - 1e-4)
    w_reg, score_ref = _load_ranking_meta(settings, mode)
    penalties = _compute_dismissal_penalties(embeddings, settings)

    z_pred = _normalize_with_ref(
        pred_rating,
        score_ref["pred_mean"] if score_ref else None,
        score_ref["pred_std"] if score_ref else None,
    )
    z_logit = _normalize_with_ref(
        logit(p_elite),
        score_ref["logit_mean"] if score_ref else None,
        score_ref["logit_std"] if score_ref else None,
    )
    composite = w_reg * z_pred + (1.0 - w_reg) * z_logit - penalties
    drivers = _explain_rows(reg_model, X_df, top_n=3, custom_labels=custom_labels)
    drivers = [
        f"{d}, -Similar to Dismissed" if pen >= 0.15 else d
        for d, pen in zip(drivers, penalties)
    ]

    out = df.copy()
    out["pred_rating"] = np.round(pred_rating, 3)
    out["p_elite"] = np.round(p_elite, 4)
    out["dismiss_penalty"] = np.round(penalties, 4)
    out["composite_score"] = np.round(composite, 4)
    out["top_drivers"] = drivers
    return out.sort_values("composite_score", ascending=False).reset_index(drop=True)


def build_exclusion_sets(
    ratings_df: pd.DataFrame,
    watched_df: pd.DataFrame,
    watchlist_df: pd.DataFrame,
    enriched_ratings_df: pd.DataFrame | None = None,
    enriched_watchlist_df: pd.DataFrame | None = None,
) -> tuple[set[int], dict[str, set[int | None]]]:
    """Build exact TMDB ID set and normalized title->years map for strict deduplication."""
    excluded_ids: set[int] = set()
    for edf in (enriched_ratings_df, enriched_watchlist_df):
        if edf is not None and "tmdb_id" in edf.columns:
            excluded_ids.update(int(x) for x in edf["tmdb_id"].dropna().tolist())

    excluded_titles: dict[str, set[int | None]] = {}
    for df in (ratings_df, watched_df, watchlist_df):
        if "Name" not in df.columns:
            continue
        years = df["Year"] if "Year" in df.columns else pd.Series([pd.NA] * len(df), index=df.index)
        for raw_name, raw_year in zip(df["Name"], years):
            if pd.isna(raw_name):
                continue
            raw_str = str(raw_name)
            yr_val: int | None = int(raw_year) if pd.notna(raw_year) else None
            norm_full = normalize_title(raw_str)
            if norm_full:
                excluded_titles.setdefault(norm_full, set()).add(yr_val)
            if ":" in raw_str:
                prefix = normalize_title(raw_str.split(":", 1)[0])
                if prefix:
                    # Anthology/series prefix matches any year (e.g., Black Mirror episodes)
                    excluded_titles.setdefault(prefix, set()).add(None)
    return excluded_ids, excluded_titles


def _year_matches(years: set[int | None] | None, candidate_year: int | None) -> bool:
    if not years or None in years or candidate_year is None:
        return True
    return any(abs(int(candidate_year) - y) <= 1 for y in years if y is not None)


def is_excluded_title(
    title: str,
    tmdb_id: int | None,
    excluded_ids: set[int],
    excluded_titles: dict[str, set[int | None]] | set[str],
    candidate_year: int | None = None,
    fuzzy_threshold: float = 92.0,
) -> bool:
    """Return True if candidate matches any watched, rated, or watchlist item (year-guarded for remakes)."""
    if tmdb_id is not None and int(tmdb_id) in excluded_ids:
        return True
    norm = normalize_title(title)
    if not norm:
        return False

    if isinstance(excluded_titles, dict):
        if norm in excluded_titles and _year_matches(excluded_titles[norm], candidate_year):
            return True
        for ex, yrs in excluded_titles.items():
            if fuzz.ratio(norm, ex) >= fuzzy_threshold and _year_matches(yrs, candidate_year):
                return True
        return False

    if norm in excluded_titles:
        return True
    for ex in excluded_titles:
        if fuzz.ratio(norm, ex) >= fuzzy_threshold:
            return True
    return False


def _fetch_discover_pool(
    client: TMDBClient,
    media_type: str,
    pool_configs: list[dict[str, Any]],
) -> list[int]:
    seen_ids: list[int] = []
    seen_set: set[int] = set()
    endpoint = f"/discover/{media_type}"
    for cfg_params in pool_configs:
        pages = int(cfg_params.pop("pages", 5))
        for page in range(1, pages + 1):
            params = {**cfg_params, "page": page}
            data = client.get(endpoint, params)
            results = data.get("results") or []
            if not results:
                break
            for item in results:
                tid = int(item["id"])
                if tid not in seen_set:
                    seen_set.add(tid)
                    seen_ids.append(tid)
    return seen_ids


def _hydrate_pool(
    client: TMDBClient,
    media_type: str,
    candidate_ids: list[int],
    max_workers: int = 8,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(hydrate_tmdb_details, client, tid, media_type)
            for tid in candidate_ids
        ]
        for fut in as_completed(futures):
            try:
                rows.append(fut.result())
            except Exception:
                continue
    return pd.DataFrame(rows)


def compute_because_you_loved(
    cand_embeddings: np.ndarray,
    ratings_df: pd.DataFrame,
    ratings_embeddings: np.ndarray,
    top_k: int = 2,
) -> list[str]:
    """Find top-k nearest films the user rated >= 4.0 for each candidate."""
    if cand_embeddings.size == 0 or ratings_embeddings.size == 0:
        return [""] * len(cand_embeddings)
    loved_mask = (ratings_df["Rating"] >= 4.0).to_numpy()
    if not loved_mask.any():
        return [""] * len(cand_embeddings)

    loved_df = ratings_df.loc[loved_mask].reset_index(drop=True)
    loved_emb = ratings_embeddings[loved_mask]
    sims = cand_embeddings @ loved_emb.T  # already L2-normalized

    out: list[str] = []
    for row_sims in sims:
        k = min(top_k, len(row_sims))
        top_idx = np.argpartition(-row_sims, k - 1)[:k]
        top_idx = top_idx[np.argsort(-row_sims[top_idx])]
        parts = [
            f"{loved_df.loc[i, 'Name']} ({loved_df.loc[i, 'Rating']:.1f}★)"
            for i in top_idx
        ]
        out.append(", ".join(parts))
    return out


def discover_hidden_pool(client: TMDBClient, media_type: str) -> pd.DataFrame:
    """Discover a broad pool of underrated (40-2000 vote) movies or series across eras/genres/languages."""
    pools: list[dict[str, Any]] = []
    if media_type == "movie":
        year_windows = [
            ("1980-01-01", "2009-12-31"),
            ("2010-01-01", "2019-12-31"),
            ("2020-01-01", "2026-12-31"),
        ]
        genre_groups = ["18|80|53", "878|9648|27", "35|10749"]
        for d_gte, d_lte in year_windows:
            for g in genre_groups:
                pools.append(
                    {
                        "vote_count.gte": 40,
                        "vote_count.lte": 2000,
                        "vote_average.gte": 6.6,
                        "with_runtime.gte": 70,
                        "primary_release_date.gte": d_gte,
                        "primary_release_date.lte": d_lte,
                        "with_genres": g,
                        "without_genres": "99,10770,10762",
                        "sort_by": "vote_average.desc",
                        "pages": 3,
                    }
                )
        for lang in ("en", "hi", "ko", "ja", "fr", "es", "de"):
            pools.append(
                {
                    "vote_count.gte": 40,
                    "vote_count.lte": 2000,
                    "vote_average.gte": 6.7,
                    "with_runtime.gte": 70,
                    "with_original_language": lang,
                    "without_genres": "99,10770,10762",
                    "sort_by": "popularity.desc",
                    "pages": 3,
                }
            )
    else:
        year_windows = [
            ("1995-01-01", "2015-12-31"),
            ("2016-01-01", "2021-12-31"),
            ("2022-01-01", "2026-12-31"),
        ]
        genre_groups = ["18|80", "10765|9648", "35"]
        for d_gte, d_lte in year_windows:
            for g in genre_groups:
                pools.append(
                    {
                        "vote_count.gte": 30,
                        "vote_count.lte": 2000,
                        "vote_average.gte": 6.8,
                        "first_air_date.gte": d_gte,
                        "first_air_date.lte": d_lte,
                        "with_genres": g,
                        "without_genres": "10762,10763,10764,10766,10767",
                        "sort_by": "vote_average.desc",
                        "pages": 3,
                    }
                )
        for lang in ("en", "hi", "ko", "ja", "de", "fr"):
            pools.append(
                {
                    "vote_count.gte": 30,
                    "vote_count.lte": 2000,
                    "vote_average.gte": 6.9,
                    "with_original_language": lang,
                    "without_genres": "10762,10763,10764,10766,10767",
                    "sort_by": "popularity.desc",
                    "pages": 3,
                }
            )

    cand_ids = _fetch_discover_pool(client, media_type, pools)
    return _hydrate_pool(client, media_type, cand_ids, max_workers=8)


def _enrich_new_pool_external(cand_df: pd.DataFrame, cfg: Settings) -> pd.DataFrame:
    """Attach IMDb, cached/fresh Wikipedia reception, and OMDb scores to a pool DataFrame."""
    if cand_df.empty or "imdb_id" not in cand_df.columns:
        return cand_df
    imdb_ids = cand_df["imdb_id"].dropna().astype(str).tolist()
    imdb_df = ensure_imdb_ratings(cfg)
    wiki_cache = fetch_wikipedia_reception_batch(imdb_ids, settings=cfg, max_new_requests=400)
    omdb_cache = fetch_omdb_batch(imdb_ids, settings=cfg, max_new_requests=400)
    return attach_external_features_to_df(cand_df, imdb_df, omdb_cache, wiki_cache)


def score_watchlist(
    settings: Settings | None = None,
    reg_model: Any = None,
    clf_model: Any = None,
    mode: str = "standard",
) -> pd.DataFrame:
    """Score all enriched watchlist films and export watchlist_ranked.csv."""
    cfg = settings or get_settings()
    paths = get_mode_paths(cfg, mode)
    rec_dir = Path(paths["rec_dir"])
    rec_dir.mkdir(parents=True, exist_ok=True)
    reg = reg_model or joblib.load(paths["reg_model"])
    clf = clf_model or joblib.load(paths["clf_model"])
    labels = build_driver_labels(cfg, mode=mode)

    wl_df = pd.read_parquet(cfg.data_dir / "tmdb_watchlist.parquet")
    emb_wl, rec_wl, probes_wl = compute_or_load_dual_embeddings(
        wl_df, cfg.data_dir / "embeddings_watchlist.npy", settings=cfg
    )
    ranked = _score_candidates(
        wl_df,
        emb_wl,
        reg,
        clf,
        reception_embeddings=rec_wl,
        probe_scores=probes_wl,
        custom_labels=labels,
        settings=cfg,
        mode=mode,
    )
    if "source" not in ranked.columns:
        ranked["source"] = "letterboxd"
    export_cols = [
        "Name",
        "Year",
        "tmdb_id",
        "media_type",
        "source",
        "pred_rating",
        "p_elite",
        "composite_score",
        "vote_average",
        "vote_count",
        "imdb_rating",
        "rt_tomatometer",
        "metacritic_score",
        "awards_text",
        "genres",
        "directors",
        "original_language",
        "runtime_min",
        "imdb_id",
        "poster_path",
        "top_drivers",
        "Letterboxd URI",
    ]
    ranked[[c for c in export_cols if c in ranked.columns]].to_csv(
        rec_dir / "watchlist_ranked.csv", index=False
    )
    return ranked


def discover_and_score_movies(
    settings: Settings | None = None,
    refresh_pool: bool = False,
    reg_model: Any = None,
    clf_model: Any = None,
    mode: str = "standard",
) -> pd.DataFrame:
    """Discover unseen movies via TMDB /discover/movie, filter exclusions, and score."""
    cfg = settings or get_settings()
    paths = get_mode_paths(cfg, mode)
    rec_dir = Path(paths["rec_dir"])
    rec_dir.mkdir(parents=True, exist_ok=True)
    reg = reg_model or joblib.load(paths["reg_model"])
    clf = clf_model or joblib.load(paths["clf_model"])
    labels = build_driver_labels(cfg, mode=mode)
    cache_path = cfg.data_dir / "tmdb_movie_candidates.parquet"

    ratings_df = pd.read_parquet(cfg.data_dir / "letterboxd_master.parquet")
    watched_df = pd.read_parquet(cfg.data_dir / "letterboxd_watched.parquet")
    watchlist_df = pd.read_parquet(cfg.data_dir / "letterboxd_watchlist.parquet")
    enriched_r = pd.read_parquet(cfg.data_dir / "tmdb_enriched.parquet")
    enriched_w = pd.read_parquet(cfg.data_dir / "tmdb_watchlist.parquet")

    ex_ids, ex_titles = build_exclusion_sets(
        ratings_df, watched_df, watchlist_df, enriched_r, enriched_w
    )

    if not refresh_pool and cache_path.exists():
        cand_df = pd.read_parquet(cache_path)
    else:
        client = TMDBClient(api_key=cfg.tmdb_api_key, base_url=cfg.tmdb_base_url)
        pools = [
            {"vote_average.gte": 7.3, "vote_count.gte": 500, "sort_by": "vote_count.desc", "pages": 15},
            {
                "with_genres": "878|9648|53|80|18",
                "vote_average.gte": 7.1,
                "vote_count.gte": 250,
                "sort_by": "vote_average.desc",
                "pages": 10,
            },
        ]
        for lang in ["hi", "ko", "ja", "de", "fr"]:
            pools.append(
                {
                    "with_original_language": lang,
                    "vote_average.gte": 7.1,
                    "vote_count.gte": 100,
                    "sort_by": "vote_count.desc",
                    "pages": 3,
                }
            )
        cand_ids = _fetch_discover_pool(client, "movie", pools)
        # Second recall channel: MovieLens 32M collaborative filtering (bypasses TMDB vote_average gate)
        cf_ids = retrieve_cf_candidate_tmdb_ids(enriched_r, ex_ids, top_n=180, settings=cfg)
        seen_c = set(cand_ids)
        for cid in cf_ids:
            if cid not in seen_c:
                seen_c.add(cid)
                cand_ids.append(cid)
        cand_df = _hydrate_pool(client, "movie", cand_ids)
        cand_df = _enrich_new_pool_external(cand_df, cfg)
        cand_df.to_parquet(cache_path, index=False)

    keep_mask = [
        not is_excluded_title(
            str(row["tmdb_title"]),
            row["tmdb_id"],
            ex_ids,
            ex_titles,
            candidate_year=int(row["release_year"]) if pd.notna(row.get("release_year")) else None,
        )
        for _, row in cand_df.iterrows()
    ]
    filtered_df = cand_df.loc[keep_mask].reset_index(drop=True)

    emb_movies, rec_movies, probes_movies = compute_or_load_dual_embeddings(
        filtered_df,
        cfg.data_dir / "embeddings_movies.npy",
        settings=cfg,
        force=refresh_pool,
    )
    ranked = _score_candidates(
        filtered_df,
        emb_movies,
        reg,
        clf,
        reception_embeddings=rec_movies,
        probe_scores=probes_movies,
        custom_labels=labels,
        settings=cfg,
        mode=mode,
    )
    export_cols = [
        "tmdb_title",
        "release_year",
        "tmdb_id",
        "pred_rating",
        "p_elite",
        "composite_score",
        "vote_average",
        "vote_count",
        "imdb_rating",
        "rt_tomatometer",
        "metacritic_score",
        "awards_text",
        "genres",
        "directors",
        "original_language",
        "runtime_min",
        "imdb_id",
        "poster_path",
        "top_drivers",
    ]
    ranked[[c for c in export_cols if c in ranked.columns]].to_csv(
        rec_dir / "movie_recommendations.csv", index=False
    )
    return ranked


def discover_and_score_series(
    settings: Settings | None = None,
    refresh_pool: bool = False,
    reg_model: Any = None,
    clf_model: Any = None,
    mode: str = "standard",
) -> pd.DataFrame:
    """Discover unseen TV series via TMDB /discover/tv, filter exclusions, and score."""
    cfg = settings or get_settings()
    paths = get_mode_paths(cfg, mode)
    rec_dir = Path(paths["rec_dir"])
    rec_dir.mkdir(parents=True, exist_ok=True)
    reg = reg_model or joblib.load(paths["reg_model"])
    clf = clf_model or joblib.load(paths["clf_model"])
    labels = build_driver_labels(cfg, mode=mode)
    cache_path = cfg.data_dir / "tmdb_tv_candidates.parquet"

    if not refresh_pool and cache_path.exists():
        cand_df = pd.read_parquet(cache_path)
    else:
        client = TMDBClient(api_key=cfg.tmdb_api_key, base_url=cfg.tmdb_base_url)
        pools = [
            {
                "vote_average.gte": 7.4,
                "vote_count.gte": 250,
                "without_genres": "10763,10764,10767,10762",
                "sort_by": "vote_count.desc",
                "pages": 15,
            },
            {
                "with_genres": "10765|9648|80|18",
                "vote_average.gte": 7.2,
                "vote_count.gte": 150,
                "without_genres": "10763,10764,10767,10762",
                "sort_by": "vote_count.desc",
                "pages": 10,
            },
        ]
        for lang in ["hi", "ko", "ja", "de"]:
            pools.append(
                {
                    "with_original_language": lang,
                    "vote_average.gte": 7.2,
                    "vote_count.gte": 50,
                    "without_genres": "10763,10764,10767,10762",
                    "sort_by": "vote_count.desc",
                    "pages": 3,
                }
            )
        cand_ids = _fetch_discover_pool(client, "tv", pools)
        cand_df = _hydrate_pool(client, "tv", cand_ids)
        cand_df = _enrich_new_pool_external(cand_df, cfg)
        cand_df.to_parquet(cache_path, index=False)

    ratings_df = pd.read_parquet(cfg.data_dir / "letterboxd_master.parquet")
    watched_df = pd.read_parquet(cfg.data_dir / "letterboxd_watched.parquet")
    watchlist_df = pd.read_parquet(cfg.data_dir / "letterboxd_watchlist.parquet")
    enriched_r = pd.read_parquet(cfg.data_dir / "tmdb_enriched.parquet")
    enriched_w = pd.read_parquet(cfg.data_dir / "tmdb_watchlist.parquet")

    ex_ids, ex_titles = build_exclusion_sets(
        ratings_df, watched_df, watchlist_df, enriched_r, enriched_w
    )
    keep_mask = [
        not is_excluded_title(
            str(row["tmdb_title"]),
            row["tmdb_id"],
            ex_ids,
            ex_titles,
            candidate_year=int(row["release_year"]) if pd.notna(row.get("release_year")) else None,
        )
        for _, row in cand_df.iterrows()
    ]
    filtered_df = cand_df.loc[keep_mask].reset_index(drop=True)

    emb_tv, rec_tv, probes_tv = compute_or_load_dual_embeddings(
        filtered_df,
        cfg.data_dir / "embeddings_tv.npy",
        settings=cfg,
        force=refresh_pool,
    )
    ranked = _score_candidates(
        filtered_df,
        emb_tv,
        reg,
        clf,
        reception_embeddings=rec_tv,
        probe_scores=probes_tv,
        custom_labels=labels,
        settings=cfg,
        mode=mode,
    )
    ranked["tv_percentile"] = np.round(
        ranked["composite_score"].rank(pct=True, method="average") * 100.0, 1
    )
    if len(ranked) >= 10:
        qs = np.quantile(ranked["composite_score"].to_numpy(dtype=float), np.linspace(0.0, 1.0, 101))
        (rec_dir / "tv_score_ref.json").write_text(
            json.dumps({"quantiles": [round(float(x), 5) for x in qs], "n": int(len(ranked))}),
            encoding="utf-8",
        )
    export_cols = [
        "tmdb_title",
        "release_year",
        "tmdb_id",
        "pred_rating",
        "tv_percentile",
        "p_elite",
        "composite_score",
        "vote_average",
        "vote_count",
        "imdb_rating",
        "rt_tomatometer",
        "metacritic_score",
        "awards_text",
        "genres",
        "directors",
        "original_language",
        "runtime_min",
        "imdb_id",
        "poster_path",
        "top_drivers",
    ]
    ranked[[c for c in export_cols if c in ranked.columns]].to_csv(
        rec_dir / "series_recommendations.csv", index=False
    )
    return ranked


def write_report(
    settings: Settings,
    watchlist_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    series_df: pd.DataFrame,
    mode: str = "standard",
) -> None:
    """Write human-readable executive summary report."""
    paths = get_mode_paths(settings, mode)
    comp = json.loads(Path(paths["comparison"]).read_text(encoding="utf-8"))
    drivers_path = Path(paths["taste_drivers"])
    drivers = json.loads(drivers_path.read_text(encoding="utf-8")) if drivers_path.exists() else {}

    rk_opt = comp.get("ranking_optimization") or {}
    lines: list[str] = [
        "# Personalized Letterboxd Taste Model & Recommender Report",
        "",
        f"- **Matched Training Samples:** {comp['n_samples']} (2026 Live Holdout: {comp['n_live_2026']})",
        f"- **Winning Regressor:** `{comp['winner_regressor']}`",
        f"- **Winning Elite Classifier:** `{comp['winner_classifier']}`",
        f"- **Recency Weight (2026 live watches):** `×{comp.get('recency_weight_live', 1.0)}`",
        (
            f"- **Optimized Composite Ranking Weight (`w_reg`):** `{rk_opt.get('ranking_weight_reg', 0.5)}` "
            f"(Nested CV NDCG@20=`{rk_opt.get('tuned_nested_cv', {}).get('ndcg_at_20', '-')}`, "
            f"2026 Holdout ρ=`{rk_opt.get('tuned_holdout', {}).get('spearman_rho', '-')}`)"
            if rk_opt
            else ""
        ),
        "",
        "## 1. Regression Model Comparison (Pre-2026 5-Fold CV & Untouched 2026 Holdout)",
        "",
        "| Model | CV RMSE | CV MAE | CV Spearman ρ | CV NDCG@20 | 2026 Holdout RMSE | 2026 Holdout ρ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in comp["regression_models"]:
        cv = m["cv"]
        ho = m["holdout_2026"]
        lines.append(
            f"| {m['name']} | {cv['rmse']:.4f} | {cv['mae']:.4f} | {cv['spearman_rho']:.4f} "
            f"| {cv['ndcg_at_20']:.4f} | {ho['rmse']:.4f} | {ho['spearman_rho']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Elite Classifier Comparison (4.5★+ or Liked)",
            "",
            "| Model | CV ROC-AUC | CV PR-AUC | CV Brier | Precision@20 | 2026 ROC-AUC |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for c in comp["classification_models"]:
        cv = c["cv"]
        ho = c["holdout_2026"]
        lines.append(
            f"| {c['name']} | {cv['roc_auc']:.4f} | {cv['pr_auc']:.4f} | {cv['brier_score']:.4f} "
            f"| {cv['precision_at_20']:.4f} | {ho['roc_auc']:.4f} |"
        )

    if drivers:
        pos_str = ", ".join(f"`{d['feature']}` ({d['importance']:+.3f})" for d in drivers.get("positive", [])[:6])
        neg_str = ", ".join(f"`{d['feature']}` ({d['importance']:+.3f})" for d in drivers.get("negative", [])[:6])
        lines.extend(["", "## 3. Top Taste Drivers", f"- **Positive:** {pos_str}", f"- **Negative:** {neg_str}"])

    lines.extend(["", "## 4. Top 15 Watchlist Picks", ""])
    lines.append("| Rank | Title | Year | Pred ★ | P(Elite) | Drivers |")
    lines.append("|---:|---|---:|---:|---:|---|")
    for idx, row in watchlist_df.head(15).iterrows():
        yr = int(row["Year"]) if pd.notna(row.get("Year")) else ""
        lines.append(
            f"| {idx + 1} | {row['Name']} | {yr} | {row['pred_rating']:.2f} | {row['p_elite']:.2%} | {row['top_drivers']} |"
        )

    lines.extend(["", "## 5. Top 20 New Movie Recommendations (Unseen)", ""])
    lines.append("| Rank | Title | Year | Lang | Pred ★ | P(Elite) | Drivers |")
    lines.append("|---:|---|---:|---|---:|---:|---|")
    for idx, row in movies_df.head(20).iterrows():
        yr = int(row["release_year"]) if pd.notna(row.get("release_year")) else ""
        lines.append(
            f"| {idx + 1} | {row['tmdb_title']} | {yr} | {row['original_language']} "
            f"| {row['pred_rating']:.2f} | {row['p_elite']:.2%} | {row['top_drivers']} |"
        )

    use_tv_pctl = int(comp.get("n_tv_train", 0)) < 100 and "tv_percentile" in series_df.columns
    tv_metric_hdr = "TV Pctl" if use_tv_pctl else "Pred ★"
    lines.extend(
        [
            "",
            "## 6. Top 20 TV Series Recommendations (Cross-Domain Transfer)",
            "",
            "> Note: TV recommendations transfer film taste weights to TMDB series metadata. "
            + (
                f"Because only {comp.get('n_tv_train', 0)} TV series are in training (<100), series are shown by within-TV percentile rather than star rating."
                if use_tv_pctl
                else "Pre-filtered to TMDB ≥ 7.2."
            ),
            "",
            f"| Rank | Series | Year | Lang | {tv_metric_hdr} | P(Elite) | Drivers |",
            "|---:|---|---:|---|---:|---:|---|",
        ]
    )
    for idx, row in series_df.head(20).iterrows():
        yr = int(row["release_year"]) if pd.notna(row.get("release_year")) else ""
        metric_val = f"{row['tv_percentile']:.1f}%" if use_tv_pctl else f"{row['pred_rating']:.2f}"
        lines.append(
            f"| {idx + 1} | {row['tmdb_title']} | {yr} | {row['original_language']} "
            f"| {metric_val} | {row['p_elite']:.2%} | {row['top_drivers']} |"
        )

    Path(paths["report"]).write_text("\n".join(lines) + "\n", encoding="utf-8")


def discover_and_score_hidden_gems(
    media_type: str,
    settings: Settings | None = None,
    refresh_pool: bool = False,
    reg_model: Any = None,
    clf_model: Any = None,
    mode: str = "standard",
) -> pd.DataFrame:
    """Discover and score underrated (vote_count <= 2000) movies or TV series."""
    cfg = settings or get_settings()
    paths = get_mode_paths(cfg, mode)
    rec_dir = Path(paths["rec_dir"])
    rec_dir.mkdir(parents=True, exist_ok=True)
    reg = reg_model or joblib.load(paths["reg_model"])
    clf = clf_model or joblib.load(paths["clf_model"])
    labels = build_driver_labels(cfg, mode=mode)

    cache_name = "tmdb_movie_gems.parquet" if media_type == "movie" else "tmdb_tv_gems.parquet"
    emb_name = "embeddings_movie_gems.npy" if media_type == "movie" else "embeddings_tv_gems.npy"
    out_name = "movie_hidden_gems.csv" if media_type == "movie" else "series_hidden_gems.csv"
    cache_path = cfg.data_dir / cache_name

    if not refresh_pool and cache_path.exists():
        cand_df = pd.read_parquet(cache_path)
    else:
        client = TMDBClient(api_key=cfg.tmdb_api_key, base_url=cfg.tmdb_base_url)
        cand_df = discover_hidden_pool(client, media_type=media_type)
        cand_df = _enrich_new_pool_external(cand_df, cfg)
        cand_df.to_parquet(cache_path, index=False)

    # Enforce <= 2000 votes and exclude kids/news/reality/soap/talk
    cand_df["vote_count"] = pd.to_numeric(cand_df["vote_count"], errors="coerce").fillna(0)
    cand_df = cand_df[(cand_df["vote_count"] >= 20) & (cand_df["vote_count"] <= 2000)].copy()

    ratings_df = pd.read_parquet(cfg.data_dir / "letterboxd_master.parquet")
    watched_df = pd.read_parquet(cfg.data_dir / "letterboxd_watched.parquet")
    watchlist_df = pd.read_parquet(cfg.data_dir / "letterboxd_watchlist.parquet")
    enriched_r = pd.read_parquet(cfg.data_dir / "tmdb_enriched.parquet")
    enriched_w = pd.read_parquet(cfg.data_dir / "tmdb_watchlist.parquet")

    ex_ids, ex_titles = build_exclusion_sets(
        ratings_df, watched_df, watchlist_df, enriched_r, enriched_w
    )
    dismissed = hidden_ids(cfg)

    keep_mask = [
        (media_type, int(row["tmdb_id"])) not in dismissed
        and not is_excluded_title(
            str(row["tmdb_title"]),
            row["tmdb_id"],
            ex_ids,
            ex_titles,
            candidate_year=int(row["release_year"]) if pd.notna(row.get("release_year")) else None,
        )
        for _, row in cand_df.iterrows()
    ]
    filtered_df = cand_df.loc[keep_mask].reset_index(drop=True)

    emb_gems, rec_gems, probes_gems = compute_or_load_dual_embeddings(
        filtered_df,
        cfg.data_dir / emb_name,
        settings=cfg,
        force=refresh_pool,
    )
    ranked = _score_candidates(
        filtered_df,
        emb_gems,
        reg,
        clf,
        reception_embeddings=rec_gems,
        probe_scores=probes_gems,
        custom_labels=labels,
        settings=cfg,
        mode=mode,
    )

    # Apply backtest-validated fame damping if enabled
    meta_path = Path(paths["metadata"])
    if meta_path.exists():
        bt = json.loads(meta_path.read_text(encoding="utf-8")).get("obscure_backtest", {})
        if bt.get("fame_damping_enabled"):
            w_reg = _load_ranking_weight(cfg, mode)
            lv = np.log1p(np.clip(ranked["vote_count"].to_numpy(dtype=float), 0.0, None))
            damped_pred = ranked["pred_rating"].to_numpy(dtype=float) - float(bt["damping_factor"]) * float(bt["fame_beta"]) * (lv - float(bt["mean_log_votes"]))
            pen = ranked["dismiss_penalty"].to_numpy(dtype=float) if "dismiss_penalty" in ranked.columns else 0.0
            ranked["gem_score"] = np.round(
                w_reg * _zscore(damped_pred) + (1.0 - w_reg) * _zscore(logit(np.clip(ranked["p_elite"].to_numpy(dtype=float), 1e-4, 1.0 - 1e-4))) - pen,
                4,
            )
            ranked = ranked.sort_values("gem_score", ascending=False).reset_index(drop=True)
        else:
            ranked["gem_score"] = ranked["composite_score"]
    else:
        ranked["gem_score"] = ranked["composite_score"]

    # Add "Because you loved..." nearest-neighbor explanations
    emb_ratings = compute_or_load_embeddings(
        enriched_r, cfg.data_dir / "embeddings_ratings.npy", settings=cfg
    )
    # Recompute aligned embeddings for ranked order
    id_to_pos = {int(tid): i for i, tid in enumerate(filtered_df["tmdb_id"].tolist())}
    aligned_emb = np.vstack([emb_gems[id_to_pos[int(tid)]] for tid in ranked["tmdb_id"].tolist()]) if len(ranked) else emb_gems
    ranked["because_you_loved"] = compute_because_you_loved(
        aligned_emb, enriched_r, emb_ratings, top_k=2
    )

    if media_type == "tv":
        ranked["tv_percentile"] = np.round(
            ranked["gem_score"].rank(pct=True, method="average") * 100.0, 1
        )

    export_cols = [
        "tmdb_title",
        "release_year",
        "tmdb_id",
        "pred_rating",
        "tv_percentile",
        "p_elite",
        "composite_score",
        "gem_score",
        "vote_average",
        "vote_count",
        "imdb_rating",
        "rt_tomatometer",
        "metacritic_score",
        "awards_text",
        "genres",
        "directors",
        "original_language",
        "runtime_min",
        "imdb_id",
        "poster_path",
        "because_you_loved",
        "top_drivers",
    ]
    ranked[[c for c in export_cols if c in ranked.columns]].to_csv(
        rec_dir / out_name, index=False
    )
    return ranked


def run_recommend(
    settings: Settings | None = None,
    refresh_pool: bool = False,
    mode: str = "standard",
) -> dict[str, pd.DataFrame]:
    """Score watchlist, discover & score unseen movies, TV series, and hidden gems."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()
    paths = get_mode_paths(cfg, mode)

    reg = joblib.load(paths["reg_model"])
    clf = joblib.load(paths["clf_model"])

    wl_ranked = score_watchlist(cfg, reg_model=reg, clf_model=clf, mode=mode)
    movie_ranked = discover_and_score_movies(
        cfg, refresh_pool=refresh_pool, reg_model=reg, clf_model=clf, mode=mode
    )
    series_ranked = discover_and_score_series(
        cfg, refresh_pool=refresh_pool, reg_model=reg, clf_model=clf, mode=mode
    )
    movie_gems = discover_and_score_hidden_gems(
        "movie", cfg, refresh_pool=refresh_pool, reg_model=reg, clf_model=clf, mode=mode
    )
    series_gems = discover_and_score_hidden_gems(
        "tv", cfg, refresh_pool=refresh_pool, reg_model=reg, clf_model=clf, mode=mode
    )

    write_report(cfg, wl_ranked, movie_ranked, series_ranked, mode=mode)
    return {
        "watchlist": wl_ranked,
        "movies": movie_ranked,
        "series": series_ranked,
        "movie_gems": movie_gems,
        "series_gems": series_gems,
    }
