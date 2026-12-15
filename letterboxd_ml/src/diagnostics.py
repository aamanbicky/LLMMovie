"""Diagnostic plots and error audit for the trained Letterboxd taste models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr
from sklearn.calibration import calibration_curve
from sklearn.metrics import root_mean_squared_error

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import Settings, get_mode_paths, get_settings
from src.features import get_active_probe_labels, get_transformed_feature_names


def _extract_feature_importance(model_obj: Any) -> pd.DataFrame:
    """Extract blended signed feature importance from linear + LightGBM ensemble."""
    if hasattr(model_obj, "reg_a_") and hasattr(model_obj, "reg_b_"):
        w_a = float(getattr(model_obj, "weight_a", 0.5))
        lin_pipe = model_obj.reg_a_
        lgb_pipe = model_obj.reg_b_
        scores: dict[str, float] = {}

        if hasattr(lin_pipe, "named_steps") and hasattr(lin_pipe.named_steps["model"], "coef_"):
            names_a = get_transformed_feature_names(lin_pipe.named_steps["prep"])
            coefs_a = np.asarray(lin_pipe.named_steps["model"].coef_, dtype=float).ravel()
            for n, c in zip(names_a, coefs_a):
                scores[n] = scores.get(n, 0.0) + w_a * float(c)

        if hasattr(lgb_pipe, "named_steps") and hasattr(lgb_pipe.named_steps["model"], "feature_importances_"):
            names_b = get_transformed_feature_names(lgb_pipe.named_steps["prep"])
            imps_b = np.asarray(lgb_pipe.named_steps["model"].feature_importances_, dtype=float).ravel()
            total_b = float(np.sum(np.abs(imps_b)))
            if total_b > 1e-8:
                # Scale normalized LightGBM importance onto linear coefficient scale preserving direction from linear head
                lin_scale = max((abs(v) for v in scores.values()), default=0.1)
                for n, imp in zip(names_b, imps_b):
                    sign = -1.0 if scores.get(n, 0.0) < 0 else 1.0
                    norm_imp = (float(imp) / total_b) * lin_scale * 3.0
                    scores[n] = scores.get(n, 0.0) + (1.0 - w_a) * sign * norm_imp

        return pd.DataFrame({"feature": list(scores.keys()), "importance": list(scores.values())})

    if hasattr(model_obj, "named_steps"):
        prep = model_obj.named_steps["prep"]
        est = model_obj.named_steps["model"]
        names = get_transformed_feature_names(prep)
        if hasattr(est, "coef_"):
            coefs = np.asarray(est.coef_, dtype=float).ravel()
            return pd.DataFrame({"feature": names, "importance": coefs})
        if hasattr(est, "feature_importances_"):
            imp = np.asarray(est.feature_importances_, dtype=float).ravel()
            return pd.DataFrame({"feature": names, "importance": imp})

    return pd.DataFrame(columns=["feature", "importance"])


def _load_friendly_map(cfg: Settings, mode: str) -> dict[str, str]:
    mapping = dict(get_active_probe_labels(cfg))
    mapping.update(
        {
            "taste_knn_rating": "Similar Rated Films (kNN)",
            "taste_elite_sim": "Similarity to 4.5★+ Favorites",
            "taste_low_sim": "Similarity to <=2.5★ Films",
            "taste_sim_gap": "Favorite vs. Dislike Gap",
            "cf_ridge_pred": "MovieLens CF Taste Match",
            "cf_knn_rating": "MovieLens CF Similar Films",
            "cf_elite_sim": "MovieLens CF Favorite Sim",
            "cf_low_sim": "MovieLens CF Dislike Sim",
            "cf_sim_gap": "MovieLens CF Taste Gap",
            "cf_ml_mean": "MovieLens Crowd Score",
            "cf_ml_log_votes": "MovieLens Popularity",
            "cf_ml_bias": "MovieLens Quality Bias",
            "cf_missing": "Outside MovieLens",
            "taste_plot_polarity": "Taste Polarity (Plot/Craft)",
            "taste_rec_polarity": "Taste Polarity (Reception)",
            "te_dir": "Director Affinity",
            "te_dop": "Cinematographer Affinity",
            "te_comp": "Composer Affinity",
            "te_writ": "Writer Affinity",
            "te_cast": "Cast Affinity",
            "te_studio": "Studio Affinity",
            "te_kw": "Keyword Affinity",
            "vote_average_media_norm": "TMDB Score (Media-Normalized)",
            "imdb_rating_media_norm": "IMDb Score (Media-Normalized)",
            "runtime_media_norm": "Runtime Fit (Media-Normalized)",
            "is_live_calibration": "Live Rating Calibration",
            "reception_missing": "Missing Critic Reception",
            "imdb_missing": "Missing IMDb Score",
            "rt_missing": "Missing RT Score",
            "mc_missing": "Missing Metacritic Score",
        }
    )
    clusters_path = Path(get_mode_paths(cfg, mode)["clusters"])
    if clusters_path.exists():
        try:
            cdata = json.loads(clusters_path.read_text(encoding="utf-8"))
            for cl in cdata.get("clusters", []):
                mapping[cl["feature"]] = cl["label"]
        except Exception:
            pass
    return mapping


def _apply_dark_plot_theme() -> None:
    """Configure Matplotlib/Seaborn for cohesive cinema-editorial dark surfaces."""
    sns.set_theme(
        style="darkgrid",
        context="notebook",
        rc={
            "figure.facecolor": "#12151c",
            "axes.facecolor": "#171b24",
            "axes.edgecolor": "#2a3140",
            "axes.labelcolor": "#d5dae3",
            "text.color": "#e8ecf2",
            "xtick.color": "#9aa4b5",
            "ytick.color": "#d5dae3",
            "grid.color": "#232936",
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
            "legend.facecolor": "#171b24",
            "legend.edgecolor": "#2a3140",
            "savefig.facecolor": "#12151c",
            "savefig.edgecolor": "#12151c",
        },
    )


def run_diagnostics(settings: Settings | None = None, mode: str = "standard") -> dict[str, Any]:
    """Generate 4 dark-themed diagnostic plots and top-20 over/under-prediction error audit CSV."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()
    paths = get_mode_paths(cfg, mode)
    prefix = str(paths["plots_prefix"])

    oof_df = pd.read_parquet(paths["oof"])
    reg_model = joblib.load(paths["reg_model"])

    _apply_dark_plot_theme()

    # 1. Predicted vs Actual
    y_true = oof_df["Rating"].to_numpy(dtype=float)
    y_pred = oof_df["pred_rating_oof"].to_numpy(dtype=float)
    rmse = float(root_mean_squared_error(y_true, y_pred))
    rho = float(spearmanr(y_true, y_pred).statistic)

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    backfill = oof_df[~oof_df["is_live_2026"]]
    live = oof_df[oof_df["is_live_2026"]]
    ax.scatter(
        backfill["Rating"],
        backfill["pred_rating_oof"],
        alpha=0.5,
        s=28,
        label="Backfill",
        color="#60a5fa",
    )
    ax.scatter(
        live["Rating"],
        live["pred_rating_oof"],
        alpha=0.85,
        s=38,
        label="2026 Live",
        color="#f59e0b",
    )
    ax.plot([0.5, 5.0], [0.5, 5.0], "--", color="#9aa4b5", lw=1.2, label="y = x")
    ax.set_xlim(0.3, 5.2)
    ax.set_ylim(1.5, 5.0)
    ax.set_xlabel("Actual Rating")
    ax.set_ylabel("OOF Predicted Rating")
    ax.set_title(f"Predicted vs Actual Rating (RMSE={rmse:.3f}, Spearman ρ={rho:.3f})", pad=10)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(cfg.plots_dir / f"{prefix}01_pred_vs_actual.png", dpi=150)
    plt.close(fig)

    # 2. Residuals by True Rating
    oof_df["residual"] = oof_df["pred_rating_oof"] - oof_df["Rating"]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    order = sorted(oof_df["Rating"].unique())
    sns.boxplot(
        data=oof_df,
        x="Rating",
        y="residual",
        order=order,
        ax=ax,
        color="#3b82f6",
        boxprops={"edgecolor": "#93c5fd"},
        medianprops={"color": "#f59e0b", "linewidth": 1.8},
        whiskerprops={"color": "#9aa4b5"},
        capprops={"color": "#9aa4b5"},
        flierprops={"markerfacecolor": "#9aa4b5", "markeredgecolor": "none", "alpha": 0.5},
    )
    ax.axhline(0.0, color="#e8ecf2", linestyle="--", linewidth=1.0, alpha=0.6)
    ax.set_xlabel("True Star Rating")
    ax.set_ylabel("Residual (Predicted - Actual)")
    ax.set_title("Residuals by True Star Rating", pad=10)
    fig.tight_layout()
    fig.savefig(cfg.plots_dir / f"{prefix}02_residuals_by_rating.png", dpi=150)
    plt.close(fig)

    # 3. Calibration Curve for Elite Classifier
    prob_true, prob_pred = calibration_curve(
        oof_df["is_elite"].to_numpy(dtype=int),
        oof_df["p_elite_oof"].to_numpy(dtype=float),
        n_bins=8,
        strategy="quantile",
    )
    fig, ax = plt.subplots(figsize=(6.5, 6.0))
    ax.plot(prob_pred, prob_true, marker="o", lw=2.2, color="#34d399", label="Elite Classifier")
    ax.plot([0, 1], [0, 1], "--", color="#9aa4b5", lw=1.0, label="Perfect Calibration")
    ax.set_xlabel("Mean Predicted P(Elite)")
    ax.set_ylabel("Observed Elite Frequency")
    ax.set_title("Elite Pick Calibration Curve (4.5★+ or Liked)", pad=10)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(cfg.plots_dir / f"{prefix}03_calibration_curve.png", dpi=150)
    plt.close(fig)

    # 4. Feature Importance (Top 15 Positive & Top 15 Negative interpretable drivers)
    imp_df = _extract_feature_importance(reg_model)
    friendly = _load_friendly_map(cfg, mode)
    if not imp_df.empty:
        imp_df["feature"] = imp_df["feature"].map(lambda f: friendly.get(f, f))
    readable_df = imp_df[
        ~imp_df["feature"].str.startswith(("emb_pca_", "rec_pca_"))
    ].copy()
    if readable_df.empty:
        readable_df = imp_df.copy()

    top_pos = readable_df.nlargest(15, "importance")
    top_neg = readable_df.nsmallest(15, "importance")
    plot_imp = (
        pd.concat([top_neg, top_pos])
        .drop_duplicates(subset=["feature"])
        .sort_values("importance", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(8.5, 8.0))
    colors = ["#f87171" if v < 0 else "#f59e0b" for v in plot_imp["importance"]]
    ax.barh(plot_imp["feature"], plot_imp["importance"], color=colors, edgecolor="none")
    ax.axvline(0.0, color="#9aa4b5", linewidth=0.9)
    ax.set_xlabel("Blended Ensemble Weight / Importance")
    ax.set_title("Top Positive & Negative Taste Drivers", pad=10)
    fig.tight_layout()
    fig.savefig(cfg.plots_dir / f"{prefix}04_feature_importance.png", dpi=150)
    plt.close(fig)

    # 5. Error Audit CSV (top 20 over-predicted + top 20 under-predicted)
    audit_cols = ["Name", "Year", "Rating", "pred_rating_oof", "residual", "genres", "original_language"]
    over = oof_df.nlargest(20, "residual")[audit_cols].assign(error_type="over_predicted")
    under = oof_df.nsmallest(20, "residual")[audit_cols].assign(error_type="under_predicted")
    audit_df = pd.concat([over, under], ignore_index=True).rename(
        columns={"pred_rating_oof": "pred_rating"}
    )
    audit_df.to_csv(paths["error_audit"], index=False)

    top_drivers_summary = {
        "positive": top_pos.sort_values("importance", ascending=False).head(10).to_dict("records"),
        "negative": top_neg.sort_values("importance", ascending=True).head(10).to_dict("records"),
    }
    Path(paths["taste_drivers"]).write_text(
        json.dumps(top_drivers_summary, indent=2), encoding="utf-8"
    )
    return top_drivers_summary
