"""FastAPI web server for viewing recommendations, rating films, and retraining ML."""

from __future__ import annotations

import ast
import base64
import hmac
import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Path as FastPath, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import Settings, get_mode_paths, get_settings
from src.diagnostics import run_diagnostics
from src.enrich_external import (
    attach_external_features_to_df,
    ensure_imdb_ratings,
    fetch_omdb_batch,
    fetch_wikipedia_reception_batch,
    run_enrich_external,
)
from src.enrich_tmdb import TMDBClient, run_enrich
from src.features import (
    _get_sentence_transformer,
    build_reception_text,
    build_semantic_text,
    compute_probe_scores,
    load_aesthetic_probes,
    reset_aesthetic_probes,
    run_features,
    save_aesthetic_probes,
)
from src.feedback import hidden_ids, record_feedback
from src.ingest import normalize_title, run_ingest
from src.recommend import (
    _hydrate_pool,
    _score_candidates,
    build_driver_labels,
    build_exclusion_sets,
    compute_because_you_loved,
    compute_tv_percentiles,
    is_excluded_title,
    run_recommend,
)
from src.taste_dna import build_taste_dna, discover_by_taste_traits
from src.title_details import (
    enrich_table_rows,
    get_rated_library,
    get_title_detail,
    get_title_trailer,
    rank_by_mood,
    resolve_external_link,
)
from src.train import run_train
from src.user_data import (
    add_to_watchlist,
    add_user_rating,
    count_pending_changes,
    export_user_watchlist_csv,
    get_user_rated_keys,
    get_user_watchlist_items,
    import_letterboxd_upload,
    remove_from_watchlist,
    remove_user_rating,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class RateRequest(BaseModel):
    name: str
    year: int | None = None
    rating: float = Field(..., ge=0.5, le=5.0)
    liked: bool = False
    tmdb_id: int | None = None
    media_type: str = "movie"
    letterboxd_uri: str | None = None
    auto_retrain: bool = False


class RetrainRequest(BaseModel):
    refresh_pool: bool = False
    mode: str = Field("standard", pattern="^(standard|datadriven|both)$")
    skip_ingest_enrich: bool = False


class ProbeItem(BaseModel):
    key: str
    label: str = Field(..., min_length=1, max_length=80)
    prompt: str = Field(..., min_length=3, max_length=500)


class ProbesSaveRequest(BaseModel):
    probes: list[ProbeItem]
    retrain: bool = False


class FeedbackRequest(BaseModel):
    tmdb_id: int
    media_type: str = Field("movie", pattern="^(movie|tv)$")
    action: str = Field(..., pattern="^(dismiss|undo_dismiss)$")
    reason: str = Field("not_my_taste", pattern="^(not_my_taste|seen_it|not_tonight)$")


class WatchlistAddRequest(BaseModel):
    tmdb_id: int
    media_type: str = Field("movie", pattern="^(movie|tv)$")
    name: str
    year: int | None = None
    pred_rating: float | None = None
    p_elite: float | None = None
    composite_score: float | None = None
    vote_average: float | None = None
    genres: list[str] = Field(default_factory=list)
    directors: list[str] = Field(default_factory=list)
    original_language: str = ""
    top_drivers: str = ""


class DeleteRateRequest(BaseModel):
    letterboxd_uri: str


class MoodRankRequest(BaseModel):
    mood: str = Field(..., min_length=1, max_length=200)
    items: list[dict[str, Any]] = Field(default_factory=list)


class TasteDiscoverRequest(BaseModel):
    cluster_id: str | None = None
    traits: list[dict[str, Any]] = Field(default_factory=list)
    exclude_traits: list[dict[str, Any]] = Field(default_factory=list)
    media_filter: str = Field("all", pattern="^(all|movie|tv)$")
    limit: int = Field(24, ge=4, le=60)
    model_mode: str = Field("standard", pattern="^(standard|datadriven)$")


class RetrainManager:
    """Thread-safe background pipeline runner with live status."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.state: dict[str, Any] = {
            "status": "idle",
            "current_step": None,
            "logs": [],
            "started_at": None,
            "finished_at": None,
            "error": None,
        }

    def start(
        self,
        cfg: Settings,
        refresh_pool: bool = False,
        mode: str = "standard",
        skip_ingest_enrich: bool = False,
    ) -> bool:
        with self._lock:
            if self.state["status"] == "running":
                return False
            self.state = {
                "status": "running",
                "mode": mode,
                "current_step": "features" if skip_ingest_enrich else "ingest",
                "logs": [f"Starting {mode} ML pipeline update..."],
                "started_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": None,
                "error": None,
            }
        thread = threading.Thread(
            target=self._run,
            args=(cfg, refresh_pool, mode, skip_ingest_enrich),
            daemon=True,
        )
        thread.start()
        return True

    def _log(self, step: str, msg: str) -> None:
        with self._lock:
            self.state["current_step"] = step
            self.state["logs"].append(msg)

    def _run(
        self,
        cfg: Settings,
        refresh_pool: bool,
        mode: str = "standard",
        skip_ingest_enrich: bool = False,
    ) -> None:
        try:
            if not skip_ingest_enrich:
                self._log("ingest", "1/6 Ingesting Letterboxd CSVs + user ratings...")
                r, w, wl = run_ingest(cfg)
                self._log("ingest", f"Ingested {len(r)} ratings, {len(w)} watched, {len(wl)} watchlist.")

                self._log("enrich", "2/6 Enriching titles via TMDB, IMDb, Wikipedia & OMDb...")
                er, ewl = run_enrich(cfg)
                run_enrich_external(cfg, include_candidates=refresh_pool, max_omdb_requests=200)
                self._log("enrich", f"Enriched {len(er)} ratings and {len(ewl)} watchlist titles.")
            else:
                self._log("features", "Using cached enriched data & embeddings...")

            self._log("features", "3/6 Updating text embeddings & feature pipeline...")
            finfo = run_features(cfg)
            self._log("features", f"Embeddings ready: {finfo['ratings_shape']}")

            modes_to_run = ["standard", "datadriven"] if mode == "both" else [mode]
            for m in modes_to_run:
                label = "Data-Driven Add-On" if m == "datadriven" else "Standard"
                self._log("train", f"4/6 Training {label} regression & elite classification models...")
                comp = run_train(cfg, mode=m)
                self._log(
                    "train",
                    f"[{label}] Winner: {comp['winner_regressor']} & {comp['winner_classifier']}",
                )

                self._log("diagnostics", f"5/6 Generating {label} diagnostic plots & error audit...")
                run_diagnostics(cfg, mode=m)

                self._log("recommend", f"6/6 Scoring {label} watchlist, movies, and TV series...")
                rec = run_recommend(cfg, refresh_pool=refresh_pool, mode=m)
                self._log(
                    "recommend",
                    f"[{label}] Done! Watchlist={len(rec['watchlist'])}, Movies={len(rec['movies'])}, Series={len(rec['series'])}.",
                )
            with self._lock:
                self.state["status"] = "done"
                self.state["current_step"] = "complete"
                self.state["finished_at"] = datetime.now(timezone.utc).isoformat()
        except Exception as exc:
            with self._lock:
                self.state["status"] = "error"
                self.state["error"] = str(exc)
                self.state["logs"].append(f"ERROR: {exc}")
                self.state["finished_at"] = datetime.now(timezone.utc).isoformat()


_QUOTED_ITEM_RE = re.compile(r"'([^']*)'|\"([^\"]*)\"")


def _parse_list_cell(val: Any) -> list[str]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    if isinstance(val, list):
        return [str(x) for x in val]
    s = str(val).strip()
    if s.startswith("[") and s.endswith("]"):
        # Handle numpy array repr like "['Action' 'Drama']" (adjacent quoted strings without commas)
        if "," not in s:
            matches = [a or b for a, b in _QUOTED_ITEM_RE.findall(s)]
            if matches:
                return [m.strip() for m in matches if m.strip()]
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            pass
    return [x.strip() for x in s.split(",") if x.strip()]


def _df_to_records(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    records: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        clean: dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, float) and pd.isna(v):
                clean[k] = None
            elif k in {"genres", "directors"}:
                clean[k] = _parse_list_cell(v)
            else:
                clean[k] = v
        records.append(clean)
    return records


def create_app(
    settings: Settings | None = None,
    demo_readonly: bool | None = None,
    demo_passcode: str | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    cfg.ensure_dirs()
    retrain_mgr = RetrainManager()

    is_readonly = (
        demo_readonly
        if demo_readonly is not None
        else os.getenv("DEMO_READONLY", "").strip().lower() in {"1", "true", "yes", "on"}
    )
    passcode = (
        demo_passcode
        if demo_passcode is not None
        else os.getenv("DEMO_PASSCODE", "").strip()
    )

    app = FastAPI(title="Letterboxd ML Taste & Recommender")

    if passcode or is_readonly:
        @app.middleware("http")
        async def _demo_guard_middleware(request: Request, call_next: Any) -> Response:
            if passcode:
                auth = request.headers.get("authorization") or ""
                ok = False
                if auth.lower().startswith("basic "):
                    try:
                        decoded = base64.b64decode(auth.split(" ", 1)[1].strip()).decode("utf-8")
                        _, _, pwd = decoded.partition(":")
                        ok = hmac.compare_digest(pwd, passcode)
                    except Exception:
                        ok = False
                if not ok:
                    return Response(
                        status_code=401,
                        content="Authentication required.",
                        headers={"WWW-Authenticate": 'Basic realm="Letterboxd Taste ML"'},
                    )

            if is_readonly and request.method in {"POST", "PUT", "PATCH", "DELETE"}:
                if request.url.path not in {"/api/mood-rank", "/api/taste-dna/discover"}:
                    return JSONResponse(
                        status_code=403,
                        content={"detail": "Read-only demo mode: edits, uploads, and retraining are disabled."},
                    )

            return await call_next(request)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=404, detail="Frontend not built yet.")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/plots/{filename}")
    def get_plot(filename: str) -> FileResponse:
        plot_path = (cfg.plots_dir / filename).resolve()
        if not plot_path.is_file() or plot_path.parent != cfg.plots_dir.resolve():
            raise HTTPException(status_code=404, detail="Plot not found.")
        return FileResponse(plot_path)

    def _filter_discovery(rows: list[dict[str, Any]], media_type: str) -> list[dict[str, Any]]:
        dismissed = hidden_ids(cfg)
        rated_uris, rated_titles = get_user_rated_keys(cfg)
        wl_items = get_user_watchlist_items(cfg)
        wl_keys = {
            (str(it.get("media_type", "movie")), int(it["tmdb_id"]))
            for it in wl_items
            if it.get("tmdb_id") is not None
        }
        out: list[dict[str, Any]] = []
        for r in rows:
            tid = r.get("tmdb_id")
            if tid is not None:
                key = (media_type, int(tid))
                if key in dismissed or key in wl_keys:
                    continue
                if f"tmdb:{media_type}:{int(tid)}" in rated_uris:
                    continue
            title_norm = normalize_title(str(r.get("tmdb_title") or r.get("Name") or ""))
            if title_norm and title_norm in rated_titles:
                continue
            out.append(r)
        return out

    def _is_datadriven_ready() -> bool:
        dd_paths = get_mode_paths(cfg, "datadriven")
        return (
            Path(dd_paths["reg_model"]).exists()
            and Path(dd_paths["clf_model"]).exists()
            and Path(dd_paths["comparison"]).exists()
        )

    @app.get("/api/overview")
    def api_overview(
        model_mode: str = Query("standard", pattern="^(standard|datadriven)$"),
    ) -> dict[str, Any]:
        paths = get_mode_paths(cfg, model_mode)
        comp_path = Path(paths["comparison"])
        drivers_path = Path(paths["taste_drivers"])
        rec_dir = Path(paths["rec_dir"])
        comp = json.loads(comp_path.read_text(encoding="utf-8")) if comp_path.exists() else {}
        drivers = (
            json.loads(drivers_path.read_text(encoding="utf-8")) if drivers_path.exists() else {}
        )
        user_r_path = cfg.data_dir / "user_ratings.csv"
        user_ratings = (
            pd.read_csv(user_r_path).fillna("").to_dict(orient="records")
            if user_r_path.exists()
            else []
        )
        wl_rows = api_watchlist(model_mode=model_mode)
        mv_acc = _filter_discovery(_df_to_records(rec_dir / "movie_recommendations.csv"), "movie")
        tv_acc = _filter_discovery(_df_to_records(rec_dir / "series_recommendations.csv"), "tv")
        mv_gems = _filter_discovery(_df_to_records(rec_dir / "movie_hidden_gems.csv"), "movie")
        tv_gems = _filter_discovery(_df_to_records(rec_dir / "series_hidden_gems.csv"), "tv")
        return {
            "model_mode": model_mode,
            "demo_readonly": is_readonly,
            "datadriven_ready": _is_datadriven_ready(),
            "plots_prefix": str(paths["plots_prefix"]),
            "comparison": comp,
            "taste_drivers": drivers,
            "user_ratings": list(reversed(user_ratings)),
            "pending_changes": count_pending_changes(cfg, mode=model_mode),
            "counts": {
                "watchlist": len(wl_rows),
                "movies": len(mv_acc),
                "series": len(tv_acc),
                "movie_gems": len(mv_gems),
                "series_gems": len(tv_gems),
            },
            "retrain_status": retrain_mgr.state,
        }

    @app.get("/api/watchlist")
    def api_watchlist(
        model_mode: str = Query("standard", pattern="^(standard|datadriven)$"),
    ) -> list[dict[str, Any]]:
        paths = get_mode_paths(cfg, model_mode)
        rec_dir = Path(paths["rec_dir"])
        dismissed = hidden_ids(cfg)
        rated_uris, rated_titles = get_user_rated_keys(cfg)
        scored = _df_to_records(rec_dir / "watchlist_ranked.csv")
        app_items = get_user_watchlist_items(cfg)

        by_uri: dict[str, dict[str, Any]] = {}
        # App items first so newly added items appear at top if unscored, or merge with scored
        for item in app_items:
            uri = str(item["Letterboxd URI"])
            by_uri[uri] = item

        merged: list[dict[str, Any]] = []
        seen_uris: set[str] = set()
        for r in scored:
            uri = str(r.get("Letterboxd URI") or "")
            mtype = str(r.get("media_type") or "movie")
            tid = r.get("tmdb_id")
            if uri in rated_uris or normalize_title(str(r.get("Name") or "")) in rated_titles:
                continue
            if tid is not None and (mtype, int(tid)) in dismissed:
                continue
            r["source"] = "app" if uri in by_uri else (r.get("source") or "letterboxd")
            r["media_type"] = mtype
            merged.append(r)
            if uri:
                seen_uris.add(uri)

        # Prepend app items not yet in scored watchlist_ranked.csv
        unscored_app: list[dict[str, Any]] = []
        for uri, item in by_uri.items():
            if uri in seen_uris:
                continue
            tid = item.get("tmdb_id")
            mtype = str(item.get("media_type") or "movie")
            if uri in rated_uris or normalize_title(str(item.get("Name") or "")) in rated_titles:
                continue
            if tid is not None and (mtype, int(tid)) in dismissed:
                continue
            unscored_app.append(item)

        return enrich_table_rows(list(reversed(unscored_app)) + merged, cfg, default_media_type="movie")

    @app.get("/api/movies")
    def api_movies(
        mode: str = Query("acclaimed", pattern="^(acclaimed|gems)$"),
        model_mode: str = Query("standard", pattern="^(standard|datadriven)$"),
    ) -> list[dict[str, Any]]:
        rec_dir = Path(get_mode_paths(cfg, model_mode)["rec_dir"])
        fname = "movie_hidden_gems.csv" if mode == "gems" else "movie_recommendations.csv"
        return enrich_table_rows(
            _filter_discovery(_df_to_records(rec_dir / fname), "movie"),
            cfg,
            default_media_type="movie",
        )

    @app.get("/api/series")
    def api_series(
        mode: str = Query("acclaimed", pattern="^(acclaimed|gems)$"),
        model_mode: str = Query("standard", pattern="^(standard|datadriven)$"),
    ) -> list[dict[str, Any]]:
        rec_dir = Path(get_mode_paths(cfg, model_mode)["rec_dir"])
        fname = "series_hidden_gems.csv" if mode == "gems" else "series_recommendations.csv"
        return enrich_table_rows(
            _filter_discovery(_df_to_records(rec_dir / fname), "tv"),
            cfg,
            default_media_type="tv",
        )

    @app.post("/api/feedback")
    def api_feedback(req: FeedbackRequest) -> dict[str, Any]:
        rec = record_feedback(
            tmdb_id=req.tmdb_id,
            media_type=req.media_type,
            action=req.action,
            reason=req.reason,
            settings=cfg,
        )
        return {"recorded": rec, "pending_changes": count_pending_changes(cfg)}

    @app.delete("/api/rate")
    def api_delete_rate(req: DeleteRateRequest) -> dict[str, Any]:
        removed = remove_user_rating(req.letterboxd_uri, settings=cfg)
        return {"removed": removed, "pending_changes": count_pending_changes(cfg)}

    @app.post("/api/watchlist")
    def api_add_watchlist(req: WatchlistAddRequest) -> dict[str, Any]:
        saved = add_to_watchlist(
            name=req.name,
            year=req.year,
            tmdb_id=req.tmdb_id,
            media_type=req.media_type,
            snapshot=req.model_dump(),
            settings=cfg,
        )
        return {"saved": saved, "pending_changes": count_pending_changes(cfg)}

    @app.delete("/api/watchlist/{media_type}/{tmdb_id}")
    def api_remove_watchlist(media_type: str, tmdb_id: int) -> dict[str, Any]:
        removed = remove_from_watchlist(media_type=media_type, tmdb_id=tmdb_id, settings=cfg)
        return {"removed": removed, "pending_changes": count_pending_changes(cfg)}

    @app.get("/api/watchlist/export.csv")
    def api_export_watchlist() -> Response:
        csv_text = export_user_watchlist_csv(cfg)
        return Response(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="letterboxd_app_watchlist.csv"'},
        )

    @app.get("/api/error-audit")
    def api_error_audit(
        model_mode: str = Query("standard", pattern="^(standard|datadriven)$"),
    ) -> list[dict[str, Any]]:
        rows = _df_to_records(Path(get_mode_paths(cfg, model_mode)["error_audit"]))
        enr_path = cfg.data_dir / "tmdb_enriched.parquet"
        if rows and enr_path.exists():
            enr = pd.read_parquet(enr_path, columns=["Name", "tmdb_title", "Year", "tmdb_id", "media_type"])
            lookup: dict[tuple[str, int | None], tuple[int, str]] = {}
            for _, er in enr.iterrows():
                if pd.isna(er.get("tmdb_id")):
                    continue
                tid = int(er["tmdb_id"])
                mt = str(er.get("media_type") or "movie")
                yr = int(er["Year"]) if pd.notna(er.get("Year")) else None
                for nm in (er.get("Name"), er.get("tmdb_title")):
                    nt = normalize_title(str(nm or ""))
                    if nt:
                        lookup.setdefault((nt, yr), (tid, mt))
                        lookup.setdefault((nt, None), (tid, mt))
            for r in rows:
                nt = normalize_title(str(r.get("Name") or ""))
                yr = int(r["Year"]) if r.get("Year") is not None else None
                hit = lookup.get((nt, yr)) or lookup.get((nt, None))
                if hit:
                    r["tmdb_id"], r["media_type"] = hit
        return rows

    @app.get("/api/probes")
    def api_get_probes() -> dict[str, Any]:
        return {"probes": load_aesthetic_probes(cfg)}

    @app.put("/api/probes")
    def api_save_probes(req: ProbesSaveRequest) -> dict[str, Any]:
        saved = save_aesthetic_probes([p.model_dump() for p in req.probes], settings=cfg)
        retrain_started = False
        if req.retrain:
            retrain_started = retrain_mgr.start(
                cfg, refresh_pool=False, mode="standard", skip_ingest_enrich=True
            )
        return {
            "probes": saved,
            "retrain_started": retrain_started,
            "state": retrain_mgr.state,
        }

    @app.post("/api/probes/reset")
    def api_reset_probes() -> dict[str, Any]:
        return {"probes": reset_aesthetic_probes(cfg)}

    @app.get("/api/datadriven/info")
    def api_datadriven_info() -> dict[str, Any]:
        dd_paths = get_mode_paths(cfg, "datadriven")
        std_paths = get_mode_paths(cfg, "standard")
        comp_path = Path(dd_paths["comparison"])
        std_comp_path = Path(std_paths["comparison"])
        drivers_path = Path(dd_paths["taste_drivers"])
        clusters_path = Path(dd_paths["clusters"])
        if not clusters_path.exists():
            clusters_path = Path(std_paths["clusters"])
        return {
            "ready": _is_datadriven_ready(),
            "comparison": json.loads(comp_path.read_text(encoding="utf-8")) if comp_path.exists() else {},
            "std_comparison": json.loads(std_comp_path.read_text(encoding="utf-8")) if std_comp_path.exists() else {},
            "taste_drivers": json.loads(drivers_path.read_text(encoding="utf-8")) if drivers_path.exists() else {},
            "clusters": json.loads(clusters_path.read_text(encoding="utf-8")) if clusters_path.exists() else {},
        }

    @app.post("/api/datadriven/activate")
    def api_datadriven_activate() -> dict[str, Any]:
        started = retrain_mgr.start(
            cfg, refresh_pool=False, mode="datadriven", skip_ingest_enrich=True
        )
        return {"started": started, "state": retrain_mgr.state}

    _GENRE_CACHE: dict[str, list[dict[str, Any]]] = {}
    _ML_CACHE: dict[str, Any] = {}
    _DISCOVER_CACHE: dict[tuple[Any, ...], tuple[float, list[dict[str, Any]]]] = {}

    def _get_ml_bundle(model_mode: str = "standard") -> dict[str, Any] | None:
        paths = get_mode_paths(cfg, model_mode)
        reg_path = Path(paths["reg_model"])
        clf_path = Path(paths["clf_model"])
        if not reg_path.exists() or not clf_path.exists():
            return None
        mtime = (reg_path.stat().st_mtime, clf_path.stat().st_mtime)
        if "st" not in _ML_CACHE:
            _ML_CACHE["st"] = _get_sentence_transformer(cfg.embedding_model)
        enr_path = cfg.data_dir / "tmdb_enriched.parquet"
        emb_path = cfg.data_dir / "embeddings_ratings.npy"
        if "ratings_df" not in _ML_CACHE and enr_path.exists() and emb_path.exists():
            _ML_CACHE["ratings_df"] = pd.read_parquet(enr_path)
            _ML_CACHE["ratings_emb"] = np.load(emb_path).astype(np.float32)

        mode_entry = _ML_CACHE.get(model_mode)
        if not mode_entry or mode_entry.get("mtime") != mtime:
            _ML_CACHE[model_mode] = {
                "reg": joblib.load(reg_path),
                "clf": joblib.load(clf_path),
                "mtime": mtime,
            }
        return {
            "reg": _ML_CACHE[model_mode]["reg"],
            "clf": _ML_CACHE[model_mode]["clf"],
            "st": _ML_CACHE["st"],
            "ratings_df": _ML_CACHE.get("ratings_df"),
            "ratings_emb": _ML_CACHE.get("ratings_emb"),
        }

    @app.get("/api/tmdb/genres")
    def api_tmdb_genres() -> dict[str, list[dict[str, Any]]]:
        if _GENRE_CACHE:
            return _GENRE_CACHE
        if cfg.tmdb_api_key:
            try:
                client = TMDBClient(api_key=cfg.tmdb_api_key, base_url=cfg.tmdb_base_url)
                _GENRE_CACHE["movie"] = client.get("/genre/movie/list").get("genres", [])
                _GENRE_CACHE["tv"] = client.get("/genre/tv/list").get("genres", [])
                return _GENRE_CACHE
            except Exception:
                pass
        return {
            "movie": [
                {"id": 28, "name": "Action"},
                {"id": 12, "name": "Adventure"},
                {"id": 16, "name": "Animation"},
                {"id": 35, "name": "Comedy"},
                {"id": 80, "name": "Crime"},
                {"id": 99, "name": "Documentary"},
                {"id": 18, "name": "Drama"},
                {"id": 14, "name": "Fantasy"},
                {"id": 27, "name": "Horror"},
                {"id": 9648, "name": "Mystery"},
                {"id": 10749, "name": "Romance"},
                {"id": 878, "name": "Science Fiction"},
                {"id": 53, "name": "Thriller"},
                {"id": 10752, "name": "War"},
            ],
            "tv": [
                {"id": 10759, "name": "Action & Adventure"},
                {"id": 16, "name": "Animation"},
                {"id": 35, "name": "Comedy"},
                {"id": 80, "name": "Crime"},
                {"id": 99, "name": "Documentary"},
                {"id": 18, "name": "Drama"},
                {"id": 9648, "name": "Mystery"},
                {"id": 10765, "name": "Sci-Fi & Fantasy"},
                {"id": 10768, "name": "War & Politics"},
            ],
        }

    @app.get("/api/tmdb/discover")
    def api_tmdb_discover(
        media_type: str = Query("movie", pattern="^(movie|tv)$"),
        genres: str = Query("", description="Comma-separated TMDB genre IDs"),
        sort_by: str = Query("popularity.desc"),
        min_rating: float = Query(6.5, ge=0.0, le=10.0),
        min_votes: int = Query(50, ge=0),
        max_votes: int | None = Query(None, ge=1),
        page: int = Query(1, ge=1, le=50),
        limit: int = Query(10, ge=1, le=20),
        hide_seen: bool = Query(True),
        model_mode: str = Query("standard", pattern="^(standard|datadriven)$"),
    ) -> list[dict[str, Any]]:
        if not cfg.tmdb_api_key:
            raise HTTPException(status_code=400, detail="TMDB_API_KEY not configured.")
        client = TMDBClient(api_key=cfg.tmdb_api_key, base_url=cfg.tmdb_base_url)
        params: dict[str, Any] = {
            "sort_by": sort_by,
            "vote_average.gte": min_rating,
            "vote_count.gte": min_votes,
            "page": page,
        }
        if genres.strip():
            params["with_genres"] = genres.strip()
        if max_votes is not None:
            params["vote_count.lte"] = max_votes
        if media_type == "tv":
            params["without_genres"] = "10762,10763,10764,10766,10767"

        dismissed = hidden_ids(cfg)
        rated_uris, rated_titles = get_user_rated_keys(cfg)
        wl_items = get_user_watchlist_items(cfg)
        wl_keys = {
            (str(it.get("media_type", "movie")), int(it["tmdb_id"]))
            for it in wl_items
            if it.get("tmdb_id") is not None
        }

        # Build full exclusion sets from watched, rated, and watchlist
        ex_ids: set[int] = set()
        ex_titles: dict[str, set[int | None]] = {rt: {None} for rt in rated_titles if rt}
        if hide_seen:
            p_r = cfg.data_dir / "letterboxd_master.parquet"
            p_w = cfg.data_dir / "letterboxd_watched.parquet"
            p_wl = cfg.data_dir / "letterboxd_watchlist.parquet"
            p_er = cfg.data_dir / "tmdb_enriched.parquet"
            p_ewl = cfg.data_dir / "tmdb_watchlist.parquet"
            if p_r.exists() and p_w.exists() and p_wl.exists():
                ex_ids, ex_titles = build_exclusion_sets(
                    pd.read_parquet(p_r),
                    pd.read_parquet(p_w),
                    pd.read_parquet(p_wl),
                    pd.read_parquet(p_er) if p_er.exists() else None,
                    pd.read_parquet(p_ewl) if p_ewl.exists() else None,
                )
                for rt in rated_titles:
                    if rt:
                        ex_titles.setdefault(rt, set()).add(None)

        raw_by_id: dict[int, dict[str, Any]] = {}
        unseen_ids: list[int] = []
        target_offset = (page - 1) * limit
        target_end = page * limit
        max_tmdb_page = page + 3
        now_ts = datetime.now(timezone.utc).timestamp()

        for tmdb_page in range(1, max_tmdb_page + 1):
            cache_key = (
                media_type,
                genres.strip(),
                sort_by,
                float(min_rating),
                int(min_votes),
                max_votes,
                tmdb_page,
            )
            cached_entry = _DISCOVER_CACHE.get(cache_key)
            if cached_entry and (now_ts - cached_entry[0]) < 300.0:
                results_raw = cached_entry[1]
            else:
                page_params = {**params, "page": tmdb_page}
                data = client.get(f"/discover/{media_type}", page_params)
                results_raw = data.get("results") or []
                if len(_DISCOVER_CACHE) >= 80:
                    _DISCOVER_CACHE.pop(next(iter(_DISCOVER_CACHE)))
                _DISCOVER_CACHE[cache_key] = (now_ts, results_raw)

            if not results_raw:
                break
            for item in results_raw:
                tid = item.get("id")
                if tid is None:
                    continue
                tid = int(tid)
                if tid in raw_by_id:
                    continue
                if (media_type, tid) in dismissed or (media_type, tid) in wl_keys:
                    continue
                if f"tmdb:{media_type}:{tid}" in rated_uris:
                    continue
                title = item.get("title") or item.get("name") or ""
                date_str = item.get("release_date") or item.get("first_air_date") or ""
                cand_year = int(date_str[:4]) if len(date_str) >= 4 and date_str[:4].isdigit() else None
                if hide_seen and is_excluded_title(title, tid, ex_ids, ex_titles, candidate_year=cand_year):
                    continue
                raw_by_id[tid] = item
                unseen_ids.append(tid)
            if len(unseen_ids) >= target_end:
                break

        cand_ids = unseen_ids[target_offset:target_end]
        if not cand_ids:
            return []

        bundle = _get_ml_bundle(model_mode)
        active_mode = model_mode
        if bundle is None and model_mode != "standard":
            bundle = _get_ml_bundle("standard")
            active_mode = "standard"

        if bundle is not None:
            try:
                hyd_df = _hydrate_pool(client, media_type, cand_ids, max_workers=8)
                if not hyd_df.empty:
                    if "imdb_id" in hyd_df.columns:
                        imdb_ids = hyd_df["imdb_id"].dropna().astype(str).tolist()
                        imdb_pq = cfg.data_dir / "imdb_ratings.parquet"
                        imdb_df = (
                            ensure_imdb_ratings(cfg)
                            if imdb_pq.exists()
                            else pd.DataFrame(columns=["imdb_id", "imdb_rating", "imdb_votes"])
                        )
                        omdb_cache = fetch_omdb_batch(imdb_ids, settings=cfg, max_new_requests=10)
                        wiki_cache = fetch_wikipedia_reception_batch(imdb_ids, settings=cfg, max_new_requests=10)
                        hyd_df = attach_external_features_to_df(hyd_df, imdb_df, omdb_cache, wiki_cache)

                    texts = [build_semantic_text(row) for _, row in hyd_df.iterrows()]
                    emb = np.asarray(
                        bundle["st"].encode(
                            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
                        ),
                        dtype=np.float32,
                    )
                    rec_texts = [build_reception_text(row) for _, row in hyd_df.iterrows()]
                    rec_emb = np.asarray(
                        bundle["st"].encode(
                            rec_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
                        ),
                        dtype=np.float32,
                    )
                    probes = compute_probe_scores(rec_emb, settings=cfg)

                    try:
                        scored = _score_candidates(
                            hyd_df,
                            emb,
                            bundle["reg"],
                            bundle["clf"],
                            reception_embeddings=rec_emb,
                            probe_scores=probes,
                            custom_labels=build_driver_labels(cfg, mode=active_mode),
                            settings=cfg,
                            mode=active_mode,
                        )
                    except Exception:
                        if active_mode != "standard":
                            std_bundle = _get_ml_bundle("standard")
                            if std_bundle is not None:
                                active_mode = "standard"
                                scored = _score_candidates(
                                    hyd_df,
                                    emb,
                                    std_bundle["reg"],
                                    std_bundle["clf"],
                                    reception_embeddings=rec_emb,
                                    probe_scores=probes,
                                    custom_labels=build_driver_labels(cfg, mode="standard"),
                                    settings=cfg,
                                    mode="standard",
                                )
                            else:
                                raise
                        else:
                            raise

                    if media_type == "tv" and not scored.empty:
                        scored["tv_percentile"] = compute_tv_percentiles(
                            scored["composite_score"], cfg, active_mode
                        )
                    if bundle.get("ratings_df") is not None and bundle.get("ratings_emb") is not None:
                        id_to_pos = {int(tid): i for i, tid in enumerate(hyd_df["tmdb_id"].tolist())}
                        aligned_emb = np.vstack([emb[id_to_pos[int(tid)]] for tid in scored["tmdb_id"].tolist()])
                        scored["because_you_loved"] = compute_because_you_loved(
                            aligned_emb, bundle["ratings_df"], bundle["ratings_emb"], top_k=2
                        )
                    else:
                        scored["because_you_loved"] = ""

                    results: list[dict[str, Any]] = []
                    for _, row in scored.iterrows():
                        tid = int(row["tmdb_id"])
                        raw = raw_by_id.get(tid, {})
                        poster = raw.get("poster_path")
                        results.append(
                            {
                                "tmdb_id": tid,
                                "media_type": media_type,
                                "imdb_id": row.get("imdb_id") or "",
                                "runtime_min": float(row["runtime_min"]) if pd.notna(row.get("runtime_min")) else None,
                                "title": row["tmdb_title"],
                                "year": int(row["release_year"]) if pd.notna(row.get("release_year")) else None,
                                "vote_average": float(row["vote_average"]) if pd.notna(row.get("vote_average")) else None,
                                "vote_count": int(row["vote_count"]) if pd.notna(row.get("vote_count")) else 0,
                                "imdb_rating": float(row["imdb_rating"]) if pd.notna(row.get("imdb_rating")) else None,
                                "rt_tomatometer": float(row["rt_tomatometer"]) if pd.notna(row.get("rt_tomatometer")) else None,
                                "metacritic_score": float(row["metacritic_score"]) if pd.notna(row.get("metacritic_score")) else None,
                                "awards_text": row.get("awards_text") or "",
                                "original_language": row.get("original_language") or "",
                                "genres": list(row.get("genres") or []),
                                "directors": list(row.get("directors") or []),
                                "pred_rating": float(row["pred_rating"]),
                                "tv_percentile": float(row["tv_percentile"]) if "tv_percentile" in scored.columns and pd.notna(row.get("tv_percentile")) else None,
                                "p_elite": float(row["p_elite"]),
                                "composite_score": float(row["composite_score"]),
                                "top_drivers": row.get("top_drivers") or "",
                                "because_you_loved": row.get("because_you_loved") or "",
                                "overview": (row.get("overview") or "")[:180],
                                "poster_url": f"https://image.tmdb.org/t/p/w185{poster}" if poster else None,
                            }
                        )
                    return enrich_table_rows(results, cfg, default_media_type=media_type)
            except Exception:
                pass

        genre_map = {
            g["id"]: g["name"] for g in api_tmdb_genres().get(media_type, [])
        }
        results_fallback: list[dict[str, Any]] = []
        for tid in cand_ids:
            item = raw_by_id[tid]
            title = item.get("title") or item.get("name") or ""
            date_str = item.get("release_date") or item.get("first_air_date") or ""
            year = int(date_str[:4]) if len(date_str) >= 4 and date_str[:4].isdigit() else None
            results_fallback.append(
                {
                    "tmdb_id": tid,
                    "media_type": media_type,
                    "title": title,
                    "year": year,
                    "vote_average": item.get("vote_average"),
                    "vote_count": item.get("vote_count"),
                    "original_language": item.get("original_language") or "",
                    "genres": [genre_map[gid] for gid in (item.get("genre_ids") or []) if gid in genre_map],
                    "overview": (item.get("overview") or "")[:180],
                    "poster_url": (
                        f"https://image.tmdb.org/t/p/w185{item['poster_path']}"
                        if item.get("poster_path")
                        else None
                    ),
                }
            )
        return enrich_table_rows(results_fallback, cfg, default_media_type=media_type)

    @app.get("/api/tmdb/search")
    def api_tmdb_search(
        q: str = Query(..., min_length=1),
        media_type: str = Query("multi", pattern="^(multi|movie|tv)$"),
    ) -> list[dict[str, Any]]:
        if not cfg.tmdb_api_key:
            raise HTTPException(status_code=400, detail="TMDB_API_KEY not configured.")
        client = TMDBClient(api_key=cfg.tmdb_api_key, base_url=cfg.tmdb_base_url)
        data = client.get(f"/search/{media_type}", {"query": q})
        results: list[dict[str, Any]] = []
        for item in (data.get("results") or [])[:12]:
            mtype = item.get("media_type") or (media_type if media_type != "multi" else "movie")
            if mtype not in {"movie", "tv"}:
                continue
            title = item.get("title") or item.get("name") or ""
            date_str = item.get("release_date") or item.get("first_air_date") or ""
            year = int(date_str[:4]) if len(date_str) >= 4 and date_str[:4].isdigit() else None
            results.append(
                {
                    "tmdb_id": item.get("id"),
                    "media_type": mtype,
                    "title": title,
                    "year": year,
                    "vote_average": item.get("vote_average"),
                    "overview": (item.get("overview") or "")[:180],
                    "poster_url": (
                        f"https://image.tmdb.org/t/p/w185{item['poster_path']}"
                        if item.get("poster_path")
                        else None
                    ),
                }
            )
        return enrich_table_rows(results, cfg)

    @app.post("/api/rate")
    def api_rate(req: RateRequest) -> dict[str, Any]:
        saved = add_user_rating(
            name=req.name,
            year=req.year,
            rating=req.rating,
            liked=req.liked,
            tmdb_id=req.tmdb_id,
            media_type=req.media_type,
            letterboxd_uri=req.letterboxd_uri,
            settings=cfg,
        )
        retrain_started = False
        if req.auto_retrain:
            retrain_started = retrain_mgr.start(cfg, refresh_pool=False)
        return {
            "saved": saved,
            "retrain_started": retrain_started,
            "pending_changes": count_pending_changes(cfg),
        }

    @app.post("/api/upload")
    async def api_upload(
        file: UploadFile = File(...),
        auto_retrain: bool = Form(False),
    ) -> dict[str, Any]:
        content = await file.read()
        try:
            updated = import_letterboxd_upload(file.filename or "upload.csv", content, settings=cfg)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        retrain_started = False
        if auto_retrain:
            retrain_started = retrain_mgr.start(cfg, refresh_pool=False)
        return {"updated_files": updated, "retrain_started": retrain_started}

    @app.post("/api/retrain")
    def api_retrain(req: RetrainRequest) -> dict[str, Any]:
        started = retrain_mgr.start(
            cfg,
            refresh_pool=req.refresh_pool,
            mode=req.mode,
            skip_ingest_enrich=req.skip_ingest_enrich,
        )
        return {"started": started, "state": retrain_mgr.state}

    @app.get("/api/retrain/status")
    def api_retrain_status() -> dict[str, Any]:
        return retrain_mgr.state

    _EMB_VIZ_CACHE: dict[tuple[str, str, str, int], dict[str, Any]] = {}

    def _load_embedding_dataset(dataset: str, space: str) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Load L2-normalized BAAI embeddings + aligned movie/show metadata for visualization."""
        suffix = "_rec" if space == "reception" else ""
        specs: dict[str, tuple[str, str, str, str]] = {
            "ratings": (f"embeddings_ratings{suffix}", "tmdb_enriched.parquet", "rated", "movie"),
            "watchlist": (f"embeddings_watchlist{suffix}", "tmdb_watchlist.parquet", "watchlist", "movie"),
            "movies": (f"embeddings_movies{suffix}", "tmdb_movie_candidates.parquet", "candidate", "movie"),
            "movie_gems": (f"embeddings_movie_gems{suffix}", "tmdb_movie_gems.parquet", "gem", "movie"),
            "tv": (f"embeddings_tv{suffix}", "tmdb_tv_candidates.parquet", "tv", "tv"),
            "tv_gems": (f"embeddings_tv_gems{suffix}", "tmdb_tv_gems.parquet", "tv_gem", "tv"),
        }
        if dataset == "all":
            order = ["ratings", "watchlist", "movies", "movie_gems", "tv", "tv_gems"]
        elif dataset in specs:
            order = [dataset]
        else:
            raise HTTPException(status_code=400, detail=f"Unknown dataset: {dataset}")

        # Build watched & watchlist sets so any candidate/gem knows its status
        watched_keys: set[tuple[str, int]] = set()
        watchlist_keys: set[tuple[str, int]] = set()
        enr_path = cfg.data_dir / "tmdb_enriched.parquet"
        if enr_path.exists():
            enr_df = pd.read_parquet(enr_path)
            for _, r in enr_df.iterrows():
                if not pd.isna(r.get("tmdb_id")):
                    mt = str(r.get("media_type") or "movie")
                    watched_keys.add((mt, int(r["tmdb_id"])))
        wl_pq = cfg.data_dir / "tmdb_watchlist.parquet"
        if wl_pq.exists():
            wl_df = pd.read_parquet(wl_pq)
            for _, r in wl_df.iterrows():
                if not pd.isna(r.get("tmdb_id")):
                    mt = str(r.get("media_type") or "movie")
                    watchlist_keys.add((mt, int(r["tmdb_id"])))
        for uw in _df_to_records(cfg.data_dir / "user_watchlist.csv"):
            if uw.get("tmdb_id") is not None:
                watchlist_keys.add((str(uw.get("media_type") or "movie"), int(uw["tmdb_id"])))
        for ur in _df_to_records(cfg.data_dir / "user_ratings.csv"):
            if ur.get("tmdb_id") is not None:
                watched_keys.add((str(ur.get("media_type") or "movie"), int(ur["tmdb_id"])))

        seen_keys: set[tuple[str, int]] = set()
        emb_chunks: list[np.ndarray] = []
        meta_rows: list[dict[str, Any]] = []

        for key in order:
            emb_stem, pq_name, source_label, default_mt = specs[key]
            emb_path = cfg.data_dir / f"{emb_stem}.npy"
            ids_path = cfg.data_dir / f"{emb_stem}.ids.json"
            pq_path = cfg.data_dir / pq_name
            if not (emb_path.exists() and ids_path.exists() and pq_path.exists()):
                if dataset != "all":
                    raise HTTPException(status_code=404, detail=f"Embeddings not found for {key} ({space}). Run features/train first.")
                continue

            arr = np.load(emb_path).astype(np.float32)
            ids = json.loads(ids_path.read_text(encoding="utf-8"))
            df = pd.read_parquet(pq_path)
            if "tmdb_id" not in df.columns or len(arr) != len(ids):
                continue

            df_dedup = df.drop_duplicates(subset=["tmdb_id"], keep="first").set_index("tmdb_id")

            keep_indices: list[int] = []
            for i, raw_id in enumerate(ids):
                if raw_id is None:
                    continue
                tid = int(raw_id)
                if tid not in df_dedup.index:
                    continue
                row = df_dedup.loc[tid]
                mt_val = row.get("media_type")
                mt = str(mt_val) if mt_val is not None and not pd.isna(mt_val) else default_mt
                item_key = (mt, tid)
                if item_key in seen_keys:
                    continue
                seen_keys.add(item_key)
                keep_indices.append(i)
                title = row.get("tmdb_title") or row.get("Name") or row.get("title") or f"TMDB {tid}"
                if pd.isna(title):
                    title = f"TMDB {tid}"
                year_val = row.get("release_year")
                year = int(year_val) if year_val is not None and not pd.isna(year_val) else None
                rating_val = row.get("Rating")
                rating = float(rating_val) if rating_val is not None and not pd.isna(rating_val) else None
                va_val = row.get("vote_average")
                vote_avg = round(float(va_val), 2) if va_val is not None and not pd.isna(va_val) else None
                imdb_val = row.get("imdb_rating")
                imdb_r = round(float(imdb_val), 1) if imdb_val is not None and not pd.isna(imdb_val) else None
                overview = row.get("overview")
                overview_str = "" if overview is None or (isinstance(overview, float) and pd.isna(overview)) else str(overview)
                meta_rows.append({
                    "tmdb_id": tid,
                    "media_type": mt,
                    "title": str(title),
                    "year": year,
                    "rating": rating,
                    "is_liked": bool(row.get("is_liked", False)) if not pd.isna(row.get("is_liked", False)) else False,
                    "genres": _parse_list_cell(row.get("genres")),
                    "directors": _parse_list_cell(row.get("directors")),
                    "vote_average": vote_avg,
                    "imdb_rating": imdb_r,
                    "source": source_label,
                    "is_watched": (item_key in watched_keys) or (source_label == "rated"),
                    "in_watchlist": (item_key in watchlist_keys) or (source_label == "watchlist"),
                    "overview": overview_str[:320],
                })

            if keep_indices:
                emb_chunks.append(arr[keep_indices])

        if not emb_chunks:
            raise HTTPException(status_code=404, detail="No embeddings available for this selection.")
        return np.vstack(emb_chunks), meta_rows

    @app.get("/api/embeddings/map")
    def api_embeddings_map(
        dataset: str = Query("ratings"),
        space: str = Query("plot"),
        method: str = Query("pca"),
    ) -> dict[str, Any]:
        emb, meta_rows = _load_embedding_dataset(dataset, space)
        cache_key = (dataset, space, method, len(meta_rows))
        if cache_key in _EMB_VIZ_CACHE:
            return _EMB_VIZ_CACHE[cache_key]

        n = len(meta_rows)
        explained: list[float] = []
        if method == "tsne" and n >= 10:
            from sklearn.manifold import TSNE

            perp = min(30, max(5, (n - 1) // 4))
            coords = TSNE(
                n_components=2,
                perplexity=perp,
                init="pca",
                learning_rate="auto",
                random_state=42,
                max_iter=600,
            ).fit_transform(emb)
        else:
            from sklearn.decomposition import PCA

            pca = PCA(n_components=2, random_state=42)
            coords = pca.fit_transform(emb)
            explained = [round(float(v) * 100, 1) for v in pca.explained_variance_ratio_]

        # Normalize coordinates to [-1, 1] for clean canvas rendering
        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
        spans = np.where((maxs - mins) > 1e-8, maxs - mins, 1.0)
        norm = 2.0 * (coords - mins) / spans - 1.0

        points = []
        for i, row in enumerate(meta_rows):
            points.append({
                **row,
                "x": round(float(norm[i, 0]), 5),
                "y": round(float(norm[i, 1]), 5),
            })

        result = {
            "dataset": dataset,
            "space": space,
            "method": method,
            "count": n,
            "explained_variance": explained,
            "points": points,
        }
        _EMB_VIZ_CACHE[cache_key] = result
        return result

    @app.get("/api/embeddings/neighbors")
    def api_embeddings_neighbors(
        dataset: str = Query("ratings"),
        space: str = Query("plot"),
        tmdb_id: int | None = Query(None),
        media_type: str | None = Query(None),
        query: str | None = Query(None),
        k: int = Query(15, ge=1, le=50),
    ) -> dict[str, Any]:
        emb, meta_rows = _load_embedding_dataset(dataset, space)
        if tmdb_id is not None:
            idx = next(
                (
                    i for i, r in enumerate(meta_rows)
                    if r["tmdb_id"] == tmdb_id and (media_type is None or r.get("media_type") == media_type)
                ),
                None,
            )
            if idx is None:
                raise HTTPException(status_code=404, detail=f"TMDB ID {tmdb_id} not found in {dataset}")
            sims = emb @ emb[idx]
            order = np.argsort(sims)[::-1]
            neighbors = []
            for j in order:
                if j == idx:
                    continue
                neighbors.append({**meta_rows[j], "similarity": round(float(sims[j]), 4)})
                if len(neighbors) >= k:
                    break
            return {"mode": "movie", "anchor": meta_rows[idx], "neighbors": neighbors}

        if query and query.strip():
            if "st" not in _ML_CACHE:
                _ML_CACHE["st"] = _get_sentence_transformer(cfg.embedding_model)
            st = _ML_CACHE["st"]
            q_vec = st.encode([query.strip()], normalize_embeddings=True, show_progress_bar=False)[0].astype(np.float32)
            sims = emb @ q_vec
            order = np.argsort(sims)[::-1][:k]
            neighbors = [{**meta_rows[j], "similarity": round(float(sims[j]), 4)} for j in order]
            return {"mode": "query", "query": query.strip(), "neighbors": neighbors}

        raise HTTPException(status_code=400, detail="Provide either tmdb_id or query")

    @app.get("/api/title/{media_type}/{tmdb_id}")
    def api_title_detail(
        media_type: str = FastPath(..., pattern="^(movie|tv)$"),
        tmdb_id: int = FastPath(..., ge=1),
        model_mode: str = Query("standard", pattern="^(standard|datadriven)$"),
    ) -> dict[str, Any]:
        return get_title_detail(
            cfg,
            media_type=media_type,
            tmdb_id=tmdb_id,
            model_mode=model_mode,
            bundle_loader=_get_ml_bundle,
        )

    @app.get("/api/title/{media_type}/{tmdb_id}/trailer")
    def api_title_trailer(
        media_type: str = FastPath(..., pattern="^(movie|tv)$"),
        tmdb_id: int = FastPath(..., ge=1),
    ) -> dict[str, Any]:
        return get_title_trailer(cfg, media_type=media_type, tmdb_id=tmdb_id)

    @app.get("/api/go/{provider}")
    def api_go_external(
        provider: str = FastPath(..., pattern="^(imdb|rt|metacritic|tmdb|letterboxd|wikipedia)$"),
        tmdb_id: int | None = Query(None),
        media_type: str = Query("movie", pattern="^(movie|tv)$"),
        imdb_id: str = Query(""),
        title: str = Query(""),
        letterboxd_uri: str = Query(""),
    ) -> RedirectResponse:
        target = resolve_external_link(
            cfg,
            provider,
            tmdb_id=tmdb_id,
            media_type=media_type,
            imdb_id=imdb_id,
            title=title,
            letterboxd_uri=letterboxd_uri,
            allow_network=True,
        )
        return RedirectResponse(url=target, status_code=302)

    @app.get("/api/rated")
    def api_rated() -> dict[str, Any]:
        return get_rated_library(cfg)

    @app.post("/api/mood-rank")
    def api_mood_rank(req: MoodRankRequest) -> dict[str, Any]:
        scores = rank_by_mood(cfg, req.mood, req.items)
        return {"mood": req.mood, "scores": scores}

    @app.get("/api/taste-dna")
    def api_taste_dna(
        model_mode: str = Query("standard", pattern="^(standard|datadriven)$"),
    ) -> dict[str, Any]:
        payload = build_taste_dna(cfg, mode=model_mode)
        return {k: v for k, v in payload.items() if not k.startswith("_")}

    @app.post("/api/taste-dna/discover")
    def api_taste_dna_discover(req: TasteDiscoverRequest) -> dict[str, Any]:
        return discover_by_taste_traits(
            cfg,
            cluster_id=req.cluster_id,
            traits=req.traits,
            exclude_traits=req.exclude_traits,
            media_filter=req.media_filter,
            limit=req.limit,
            mode=req.model_mode,
        )

    return app


app = create_app()
