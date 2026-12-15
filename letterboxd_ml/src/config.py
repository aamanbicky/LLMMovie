"""Configuration management for letterboxd_ml."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Immutable pipeline configuration loaded from .env and defaults."""

    letterboxd_dir: Path
    data_dir: Path
    models_dir: Path
    outputs_dir: Path
    plots_dir: Path
    tmdb_api_key: str
    tmdb_base_url: str = "https://api.themoviedb.org/3"
    omdb_api_key: str = ""
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    random_seed: int = 42
    elite_threshold: float = 4.5
    temporal_cutoff: str = "2026-01-01"

    def ensure_dirs(self) -> None:
        """Create required output and cache directories if missing."""
        for directory in (
            self.data_dir,
            self.models_dir,
            self.outputs_dir,
            self.plots_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def get_mode_paths(settings: Settings, mode: str = "standard") -> dict[str, str | Path]:
    """Return artifact paths for 'standard' vs. 'datadriven' model modes."""
    if mode not in {"standard", "datadriven"}:
        raise ValueError(f"Unsupported model mode: {mode}")
    if mode == "standard":
        return {
            "reg_model": settings.models_dir / "reg_best.joblib",
            "clf_model": settings.models_dir / "clf_elite_best.joblib",
            "metadata": settings.models_dir / "metadata.json",
            "comparison": settings.outputs_dir / "model_comparison.json",
            "oof": settings.data_dir / "oof_predictions.parquet",
            "taste_drivers": settings.outputs_dir / "taste_drivers.json",
            "error_audit": settings.outputs_dir / "error_audit.csv",
            "plots_prefix": "",
            "rec_dir": settings.outputs_dir,
            "report": settings.outputs_dir / "report.md",
            "clusters": settings.outputs_dir / "datadriven_clusters.json",
        }
    rec_dir = settings.outputs_dir / "datadriven"
    return {
        "reg_model": settings.models_dir / "reg_datadriven.joblib",
        "clf_model": settings.models_dir / "clf_elite_datadriven.joblib",
        "metadata": settings.models_dir / "metadata_datadriven.json",
        "comparison": settings.outputs_dir / "model_comparison_datadriven.json",
        "oof": settings.data_dir / "oof_predictions_datadriven.parquet",
        "taste_drivers": settings.outputs_dir / "taste_drivers_datadriven.json",
        "error_audit": settings.outputs_dir / "error_audit_datadriven.csv",
        "plots_prefix": "datadriven_",
        "rec_dir": rec_dir,
        "report": rec_dir / "report.md",
        "clusters": settings.outputs_dir / "datadriven_clusters.json",
    }


def _discover_letterboxd_dir() -> Path:
    """Locate the newest letterboxd-* export directory beside the project if env var is unset."""
    parent = PROJECT_ROOT.parent
    candidates = sorted(
        (p for p in parent.glob("letterboxd-*") if p.is_dir() and (p / "ratings.csv").exists()),
        key=lambda p: p.name,
        reverse=True,
    )
    if candidates:
        return candidates[0]
    return parent / "letterboxd-aamanbicky-2026-12-13-11-46-utc"


def get_settings(env_path: Path | None = None) -> Settings:
    """Load settings from .env and environment variables."""
    load_dotenv(dotenv_path=env_path or (PROJECT_ROOT / ".env"), override=False)

    env_lb = os.getenv("LETTERBOXD_DIR", "").strip()
    letterboxd_dir = (
        Path(env_lb).expanduser().resolve() if env_lb else _discover_letterboxd_dir().resolve()
    )

    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"
    outputs_dir = PROJECT_ROOT / "outputs"
    plots_dir = outputs_dir / "plots"

    return Settings(
        letterboxd_dir=letterboxd_dir,
        data_dir=data_dir,
        models_dir=models_dir,
        outputs_dir=outputs_dir,
        plots_dir=plots_dir,
        tmdb_api_key=os.getenv("TMDB_API_KEY", "").strip(),
        omdb_api_key=os.getenv("OMDB_API_KEY", "").strip(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip(),
        random_seed=int(os.getenv("RANDOM_SEED", "42")),
        temporal_cutoff=os.getenv("TEMPORAL_CUTOFF", "2026-01-01").strip() or "2026-01-01",
    )
