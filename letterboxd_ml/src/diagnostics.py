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
    """Extract signed or magnitude feature importance from the winning regressor."""
    # Unwrap WeightedBlendRegressor if needed
    if hasattr(model_obj, "reg_a_") and hasattr(model_obj, "reg_b_"):
        lin_pipe = model_obj.reg_a_
        prep = lin_pipe.named_steps["prep"]
        est = lin_pipe.named_steps["model"]
        names = get_transformed_feature_names(prep)
        coefs = np.asarray(est.coef_, dtype=float).ravel()
        return pd.DataFrame({"feature": names, "importance": coefs})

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
            "te_studio": "Studio Affinity",
            "te_kw": "Keyword Affinity",
            "imdb_missing": "Missing IMDb Score",
            "rt_missing": "Missing RT Score",
            "mc_missing": "Missing Metacritic Score",
        }
    )
    if mode == "datadriven":
        clusters_path = get_mode_paths(cfg, "datadriven")["clusters"]
        if Path(clusters_path).exists():
            try:
                cdata = json.loads(Path(clusters_path).read_text(encoding="utf-8"))
                for cl in cdata.get("clusters", []):
                    mapping[cl["feature"]] = cl["label"]
            except Exception:
                pass
    return mapping


def run_diagnostics(settings: Settings | None = None, mode: str = "standard") -> dict[str, Any]:
    """Generate 4 diagnostic plots and top-20 over/under-prediction error audit CSV."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()
    paths = get_mode_paths(cfg, mode)
    prefix = str(paths["plots_prefix"])

    oof_df = pd.read_parquet(paths["oof"])
    reg_model = joblib.load(paths["reg_model"])

    sns.set_theme(style="whitegrid", context="notebook")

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
        alpha=0.45,
        s=28,
        label="2025 Backfill",
        color="#3b82f6",
    )
    ax.scatter(
        live["Rating"],
        live["pred_rating_oof"],
        alpha=0.75,
        s=36,
        label="2026 Live",
        color="#ef4444",
    )
    ax.plot([0.5, 5.0], [0.5, 5.0], "k--", lw=1.2, label="y = x")
    ax.set_xlim(0.3, 5.2)
    ax.set_ylim(1.5, 5.0)
    ax.set_xlabel("Actual Rating")
    ax.set_ylabel("OOF Predicted Rating")
    ax.set_title(f"Predicted vs Actual Rating (RMSE={rmse:.3f}, Spearman ρ={rho:.3f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(cfg.plots_dir / f"{prefix}01_pred_vs_actual.png", dpi=150)
    plt.close(fig)

    # 2. Residuals by True Rating
    oof_df["residual"] = oof_df["pred_rating_oof"] - oof_df["Rating"]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    order = sorted(oof_df["Rating"].unique())
    sns.boxplot(data=oof_df, x="Rating", y="residual", order=order, ax=ax, color="#60a5fa")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel("True Star Rating")
    ax.set_ylabel("Residual (Predicted - Actual)")
    ax.set_title("Residuals by True Star Rating")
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
    ax.plot(prob_pred, prob_true, marker="o", lw=2, color="#10b981", label="Elite Classifier")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, label="Perfect Calibration")
    ax.set_xlabel("Mean Predicted P(Elite)")
    ax.set_ylabel("Observed Elite Frequency")
    ax.set_title("Elite Pick Calibration Curve (4.5★+ or Liked)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(cfg.plots_dir / f"{prefix}03_calibration_curve.png", dpi=150)
    plt.close(fig)

    # 4. Feature Importance (Top 15 Positive & Top 15 Negative interpretable drivers)
    imp_df = _extract_feature_importance(reg_model)
    friendly = _load_friendly_map(cfg, mode)
    if not imp_df.empty:
        imp_df["feature"] = imp_df["feature"].map(lambda f: friendly.get(f, f))
    # Filter out raw PCA components so human-readable drivers shine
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
    colors = ["#ef4444" if v < 0 else "#2563eb" for v in plot_imp["importance"]]
    ax.barh(plot_imp["feature"], plot_imp["importance"], color=colors)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Standardized Coefficient / Importance")
    ax.set_title("Top Positive & Negative Taste Drivers")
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
