"""Model benchmarking, CV + temporal holdout evaluation, and model persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.optimize import minimize_scalar
from scipy.special import logit
from scipy.stats import kendalltau, spearmanr
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, HuberRegressor, LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    ndcg_score,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import Settings, get_mode_paths, get_settings
from src.features import (
    build_feature_matrix_df,
    compute_or_load_dual_embeddings,
    get_probes_path,
    get_transformed_feature_names,
    make_preprocessor,
)


class SampleWeightPipeline(Pipeline):
    """Pipeline that forwards top-level `sample_weight` to the final `model` step."""

    def fit(
        self,
        X: Any,
        y: Any = None,
        sample_weight: np.ndarray | None = None,
        **params: Any,
    ) -> "SampleWeightPipeline":
        if sample_weight is not None:
            params["model__sample_weight"] = sample_weight
        return super().fit(X, y, **params)


class WeightedBlendRegressor(BaseEstimator, RegressorMixin):
    """Convex combination of two fitted-together regression pipelines."""

    def __init__(self, reg_a: Any, reg_b: Any, weight_a: float = 0.5) -> None:
        self.reg_a = reg_a
        self.reg_b = reg_b
        self.weight_a = weight_a

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "WeightedBlendRegressor":
        if sample_weight is not None:
            self.reg_a_ = clone(self.reg_a).fit(X, y, model__sample_weight=sample_weight)
            self.reg_b_ = clone(self.reg_b).fit(X, y, model__sample_weight=sample_weight)
        else:
            self.reg_a_ = clone(self.reg_a).fit(X, y)
            self.reg_b_ = clone(self.reg_b).fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p_a = self.reg_a_.predict(X)
        p_b = self.reg_b_.predict(X)
        return self.weight_a * p_a + (1.0 - self.weight_a) * p_b


def _fit_with_weight(estimator: Any, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None) -> Any:
    est = clone(estimator)
    if sample_weight is None:
        return est.fit(X, y)
    if isinstance(est, (WeightedBlendRegressor, SampleWeightPipeline, CalibratedClassifierCV)):
        return est.fit(X, y, sample_weight=sample_weight)
    if isinstance(est, Pipeline):
        return est.fit(X, y, model__sample_weight=sample_weight)
    return est.fit(X, y)


def _zscore(arr: np.ndarray) -> np.ndarray:
    std = float(np.std(arr))
    if std < 1e-8:
        return np.zeros_like(arr)
    return (arr - float(np.mean(arr))) / std


def optimize_ranking_weight(
    y_true_pre: np.ndarray,
    oof_reg_pre: np.ndarray,
    oof_clf_pre: np.ndarray,
    splits_pre: list[tuple[np.ndarray, np.ndarray]],
    y_true_ho: np.ndarray,
    ho_reg: np.ndarray,
    ho_clf: np.ndarray,
) -> dict[str, Any]:
    """Tune composite weight `w_reg` on pre-2026 OOF via nested CV to maximize ranking quality."""
    grid = (0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)

    def _score_blend(y_t: np.ndarray, r_p: np.ndarray, c_p: np.ndarray, w: float) -> tuple[float, float, float]:
        comp = w * _zscore(r_p) + (1.0 - w) * _zscore(logit(np.clip(c_p, 1e-4, 1.0 - 1e-4)))
        k = min(20, len(y_t))
        ndcg = float(ndcg_score(y_t.reshape(1, -1), comp.reshape(1, -1), k=k))
        rho = float(spearmanr(y_t, comp).statistic)
        rho = 0.0 if np.isnan(rho) else rho
        return 0.5 * ndcg + 0.5 * rho, ndcg, rho

    # Nested CV evaluation for tuned ranking weight
    nested_scores = np.zeros(len(y_true_pre), dtype=np.float64)
    chosen_ws: list[float] = []
    for tr, va in splits_pre:
        best_w_fold = max(grid, key=lambda w: _score_blend(y_true_pre[tr], oof_reg_pre[tr], oof_clf_pre[tr], w)[0])
        chosen_ws.append(best_w_fold)
        nested_scores[va] = best_w_fold * _zscore(oof_reg_pre[va]) + (1.0 - best_w_fold) * _zscore(
            logit(np.clip(oof_clf_pre[va], 1e-4, 1.0 - 1e-4))
        )

    best_w_all = max(grid, key=lambda w: _score_blend(y_true_pre, oof_reg_pre, oof_clf_pre, w)[0])
    _, base_cv_ndcg, base_cv_rho = _score_blend(y_true_pre, oof_reg_pre, oof_clf_pre, 0.5)
    nested_cv_ndcg = float(ndcg_score(y_true_pre.reshape(1, -1), nested_scores.reshape(1, -1), k=min(20, len(y_true_pre))))
    nested_cv_rho = float(spearmanr(y_true_pre, nested_scores).statistic)

    _, base_ho_ndcg, base_ho_rho = _score_blend(y_true_ho, ho_reg, ho_clf, 0.5)
    _, opt_ho_ndcg, opt_ho_rho = _score_blend(y_true_ho, ho_reg, ho_clf, best_w_all)

    return {
        "ranking_weight_reg": float(best_w_all),
        "baseline_w050_cv": {"ndcg_at_20": round(base_cv_ndcg, 5), "spearman_rho": round(base_cv_rho, 5)},
        "tuned_nested_cv": {"ndcg_at_20": round(nested_cv_ndcg, 5), "spearman_rho": round(nested_cv_rho, 5)},
        "baseline_w050_holdout": {"ndcg_at_20": round(base_ho_ndcg, 5), "spearman_rho": round(base_ho_rho, 5)},
        "tuned_holdout": {"ndcg_at_20": round(opt_ho_ndcg, 5), "spearman_rho": round(opt_ho_rho, 5)},
    }


def evaluate_obscure_backtest(
    vote_counts: np.ndarray,
    y_true: np.ndarray,
    oof_preds: np.ndarray,
    vote_threshold: int = 1500,
) -> dict[str, Any]:
    """Backtest fame-damped scoring on low-vote (<1500) rated films."""
    low = np.asarray(vote_counts, dtype=float) < float(vote_threshold)
    if int(low.sum()) < 20:
        return {
            "n_obscure": int(low.sum()),
            "fame_damping_enabled": False,
            "winner_rho": 0.0,
            "damped_rho": 0.0,
            "damping_factor": 0.0,
            "fame_beta": 0.0,
            "mean_log_votes": 0.0,
            "top20_share_ge_4": 0.0,
            "base_share_ge_4": 0.0,
        }

    lv = np.log1p(np.clip(np.asarray(vote_counts, dtype=float), 0.0, None))
    mean_lv = float(np.mean(lv))
    var_lv = float(np.var(lv))
    beta = float(np.cov(oof_preds, lv)[0, 1] / var_lv) if var_lv > 1e-8 else 0.0

    winner_rho = float(spearmanr(oof_preds[low], y_true[low]).statistic)
    q80 = float(np.quantile(oof_preds[low], 0.8))
    top20_share = float(np.mean(y_true[low][oof_preds[low] >= q80] >= 4.0))
    base_share = float(np.mean(y_true[low] >= 4.0))

    best_factor = 0.0
    best_rho = winner_rho
    for factor in (0.25, 0.5, 0.75, 1.0):
        damped = oof_preds - factor * beta * (lv - mean_lv)
        rho_d = float(spearmanr(damped[low], y_true[low]).statistic)
        if rho_d > best_rho:
            best_rho = rho_d
            best_factor = factor

    enabled = best_rho >= winner_rho and best_factor > 0.0
    return {
        "n_obscure": int(low.sum()),
        "fame_damping_enabled": bool(enabled),
        "winner_rho": round(0.0 if np.isnan(winner_rho) else winner_rho, 4),
        "damped_rho": round(0.0 if np.isnan(best_rho) else best_rho, 4),
        "damping_factor": float(best_factor if enabled else 0.0),
        "fame_beta": round(beta, 5),
        "mean_log_votes": round(mean_lv, 4),
        "top20_share_ge_4": round(top20_share, 4),
        "base_share_ge_4": round(base_share, 4),
    }


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    rho = float(spearmanr(y_true, y_pred).statistic)
    tau = float(kendalltau(y_true, y_pred).statistic)
    k = min(20, len(y_true))
    ndcg20 = float(ndcg_score(y_true.reshape(1, -1), y_pred.reshape(1, -1), k=k))
    return {
        "rmse": round(rmse, 5),
        "mae": round(mae, 5),
        "r2": round(r2, 5),
        "spearman_rho": round(0.0 if np.isnan(rho) else rho, 5),
        "kendall_tau": round(0.0 if np.isnan(tau) else tau, 5),
        "ndcg_at_20": round(ndcg20, 5),
    }


def compute_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    roc = float(roc_auc_score(y_true, y_prob))
    pr = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    order = np.argsort(-y_prob)
    p_at_20 = float(np.mean(y_true[order[: min(20, len(order))]]))
    total_pos = max(1, int(np.sum(y_true)))
    r_at_50 = float(np.sum(y_true[order[: min(50, len(order))]]) / total_pos)
    return {
        "roc_auc": round(roc, 5),
        "pr_auc": round(pr, 5),
        "brier_score": round(brier, 5),
        "precision_at_20": round(p_at_20, 5),
        "recall_at_50": round(r_at_50, 5),
    }


def _augment_missing_external(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    sample_weight: np.ndarray | None = None,
    frac: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray | None]:
    """Append a small fraction of training rows with OMDb/Wikipedia masked so the model
    generalizes cleanly onto newly discovered TMDB candidates lacking external critic scores."""
    n = len(X_tr)
    k = int(round(n * frac))
    if k < 8:
        return X_tr, y_tr, sample_weight
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=k, replace=False)
    X_mask = X_tr.iloc[idx].copy()
    for col in ("rt_tomatometer", "metacritic_score"):
        if col in X_mask.columns:
            X_mask[col] = np.nan
    for col in ("rt_missing", "mc_missing", "reception_missing"):
        if col in X_mask.columns:
            X_mask[col] = 1.0
    for col in ("oscar_wins", "oscar_noms", "log_award_wins", "log_award_noms", "rt_vs_mc_gap"):
        if col in X_mask.columns:
            X_mask[col] = 0.0
    emb_cols = [c for c in X_mask.columns if c.startswith("emb_")]
    rec_cols = [c for c in X_mask.columns if c.startswith("rec_emb_")]
    if len(emb_cols) == len(rec_cols) and emb_cols:
        X_mask[rec_cols] = X_mask[emb_cols].to_numpy()

    X_aug = pd.concat([X_tr, X_mask], ignore_index=True)
    y_aug = np.concatenate([y_tr, y_tr[idx]])
    base_w = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    w_aug = np.concatenate([base_w, base_w[idx] * 0.35])
    return X_aug, y_aug, w_aug


def _cv_oof_predict(
    estimator: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    is_clf: bool = False,
) -> np.ndarray:
    oof = np.zeros(len(y), dtype=np.float64)
    for fold_i, (train_idx, val_idx) in enumerate(splits):
        X_tr, y_tr, w_tr = _augment_missing_external(
            X.iloc[train_idx], y[train_idx], frac=0.15, seed=42 + fold_i
        )
        est = _fit_with_weight(estimator, X_tr, y_tr, w_tr)
        if is_clf:
            oof[val_idx] = est.predict_proba(X.iloc[val_idx])[:, 1]
        else:
            oof[val_idx] = est.predict(X.iloc[val_idx])
    return oof


def _temporal_eval(
    estimator: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    is_live: np.ndarray,
    is_clf: bool = False,
) -> tuple[dict[str, float], np.ndarray]:
    train_idx = np.where(~is_live)[0]
    test_idx = np.where(is_live)[0]
    X_tr, y_tr, w_tr = _augment_missing_external(X.iloc[train_idx], y[train_idx], frac=0.15, seed=99)
    est = _fit_with_weight(estimator, X_tr, y_tr, w_tr)
    if is_clf:
        preds = est.predict_proba(X.iloc[test_idx])[:, 1]
        return compute_classification_metrics(y[test_idx], preds), preds
    preds = est.predict(X.iloc[test_idx])
    metrics = compute_regression_metrics(y[test_idx], preds)
    # Bias-adjusted holdout RMSE isolates ranking/fit error from the backfill-to-live mean shift
    mean_shift = float(np.mean(preds) - np.mean(y[test_idx]))
    rmse_adj = float(root_mean_squared_error(y[test_idx], preds - mean_shift))
    metrics["mean_shift"] = round(mean_shift, 5)
    metrics["rmse_bias_adjusted"] = round(rmse_adj, 5)
    return metrics, preds


def _make_reg_pipeline(
    regressor: Any,
    emb_dim: int,
    pca_dim: int = 0,
    random_seed: int = 42,
    include_probes: bool = False,
    include_taste_vectors: bool = True,
    include_taste_knn: bool = True,
    knn_k: int = 20,
    cf_alpha: float = 15.0,
) -> Pipeline:
    rec_dim = max(8, min(16, pca_dim)) if include_taste_vectors and pca_dim > 0 else 0
    return SampleWeightPipeline(
        [
            (
                "prep",
                make_preprocessor(
                    emb_dim=emb_dim,
                    pca_dim=pca_dim,
                    rec_pca_dim=rec_dim,
                    random_seed=random_seed,
                    include_probes=include_probes,
                    include_taste_vectors=include_taste_vectors,
                    include_taste_knn=include_taste_knn,
                    knn_k=knn_k,
                    cf_alpha=cf_alpha,
                ),
            ),
            ("model", regressor),
        ]
    )


def _summarize_datadriven_clusters(
    winner_reg_fitted: Any,
    X_full: pd.DataFrame,
    ratings_df: pd.DataFrame,
) -> dict[str, Any]:
    """Extract human-readable descriptions of learned polarity axes and taste clusters."""
    pipe = winner_reg_fitted.reg_a_ if hasattr(winner_reg_fitted, "reg_a_") else winner_reg_fitted
    if not hasattr(pipe, "named_steps"):
        return {}
    prep = pipe.named_steps["prep"]
    est = pipe.named_steps["model"]
    if "taste_vec" not in prep.named_transformers_:
        return {}

    tv_pipe = prep.named_transformers_["taste_vec"]
    tv = tv_pipe.named_steps["tv"]
    emb_cols = [c for c in X_full.columns if c.startswith("emb_")]
    rec_cols = [c for c in X_full.columns if c.startswith("rec_emb_")]
    scores = tv.transform(X_full[emb_cols + rec_cols])  # shape (n, 2 + n_clusters)

    names = get_transformed_feature_names(prep)
    weights: dict[str, float] = {}
    if hasattr(est, "coef_"):
        coefs = np.asarray(est.coef_, dtype=float).ravel()
        weights = {n: round(float(c), 4) for n, c in zip(names, coefs) if n.startswith("taste_")}
    elif hasattr(est, "feature_importances_"):
        imps = np.asarray(est.feature_importances_, dtype=float).ravel()
        weights = {n: round(float(c), 4) for n, c in zip(names, imps) if n.startswith("taste_")}

    titles = [
        f"{row['Name']} ({int(row['Year'])})" if pd.notna(row.get("Year")) else str(row["Name"])
        for _, row in ratings_df.iterrows()
    ]
    ratings = ratings_df["Rating"].to_numpy(dtype=float)

    plot_pol = scores[:, 0]
    top_pol_idx = np.argsort(-plot_pol)[:5]
    bot_pol_idx = np.argsort(plot_pol)[:5]

    elite_mask = ratings >= 4.5
    if int(elite_mask.sum()) < tv.n_clusters:
        elite_mask = ratings >= float(np.quantile(ratings, 0.75))

    clust_scores = scores[:, 2:]
    elite_idx = np.where(elite_mask)[0]
    nearest_cluster = np.argmax(clust_scores[elite_idx], axis=1) if len(elite_idx) else np.array([])

    clusters: list[dict[str, Any]] = []
    for j in range(tv.n_clusters):
        feat_name = f"taste_cluster_{j}"
        member_pos = elite_idx[nearest_cluster == j] if len(elite_idx) else np.array([], dtype=int)
        if len(member_pos) == 0:
            top_idx = np.argsort(-clust_scores[:, j])[:4]
            avg_r = float(np.mean(ratings[top_idx])) if len(top_idx) else 0.0
        else:
            sorted_members = member_pos[np.argsort(-clust_scores[member_pos, j])]
            top_idx = sorted_members[:4]
            avg_r = float(np.mean(ratings[member_pos]))

        reps = [
            {"title": titles[idx], "rating": float(ratings[idx])}
            for idx in top_idx
        ]
        short_names = [
            str(ratings_df.iloc[idx]["Name"]) for idx in top_idx[:2]
        ]
        short_label = f"Cluster {j + 1}: {', '.join(short_names)}" if short_names else f"Cluster {j + 1}"
        clusters.append(
            {
                "feature": feat_name,
                "label": short_label,
                "size": int(len(member_pos)),
                "mean_rating": round(avg_r, 2),
                "weight": weights.get(feat_name, 0.0),
                "top_films": reps,
            }
        )

    return {
        "feature_mode": "datadriven",
        "polarity": {
            "plot_weight": weights.get("taste_plot_polarity", 0.0),
            "rec_weight": weights.get("taste_rec_polarity", 0.0),
            "most_aligned": [
                {"title": titles[i], "rating": float(ratings[i])} for i in top_pol_idx
            ],
            "least_aligned": [
                {"title": titles[i], "rating": float(ratings[i])} for i in bot_pol_idx
            ],
        },
        "clusters": clusters,
    }


def run_train(settings: Settings | None = None, mode: str = "standard") -> dict[str, Any]:
    """Benchmark all regression and classification models; persist winners & comparison."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()
    paths = get_mode_paths(cfg, mode)
    Path(paths["rec_dir"]).mkdir(parents=True, exist_ok=True)
    # Unified architecture: combine leak-free TasteKNN + OOF TasteVectors + Reception + CF.
    # Include the 8 aesthetic probes when explicitly customized by the user in Standard mode.
    include_probes = (mode == "standard") and get_probes_path(cfg).exists()
    include_taste_vectors = True
    include_taste_knn = True

    ratings_df = pd.read_parquet(cfg.data_dir / "tmdb_enriched.parquet")
    emb_ratings, rec_ratings, probe_ratings = compute_or_load_dual_embeddings(
        ratings_df, cfg.data_dir / "embeddings_ratings.npy", settings=cfg
    )
    X_full = build_feature_matrix_df(
        ratings_df,
        emb_ratings,
        reception_embeddings=rec_ratings,
        probe_scores=probe_ratings,
        settings=cfg,
    )

    y_reg = ratings_df["Rating"].to_numpy(dtype=np.float64)
    y_clf = ratings_df["is_elite"].to_numpy(dtype=int)
    is_live = ratings_df["is_live_2026"].to_numpy(dtype=bool)
    strata = ratings_df["rating_bin"].astype(str).to_numpy()

    # Tune and select strictly on pre-2026 rows; keep 2026 rows as an untouched temporal holdout
    pre_idx = np.where(~is_live)[0]
    live_idx = np.where(is_live)[0]
    X_pre = X_full.iloc[pre_idx]
    y_reg_pre = y_reg[pre_idx]
    y_clf_pre = y_clf[pre_idx]
    strata_pre = strata[pre_idx]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg.random_seed)
    splits_pre = list(skf.split(X_pre, strata_pre))
    emb_dim = emb_ratings.shape[1]

    reg_results: list[dict[str, Any]] = []
    reg_candidates: dict[str, tuple[Any, np.ndarray, np.ndarray]] = {}

    # Baseline 0: Dummy
    dummy_pipe = Pipeline([("model", DummyRegressor(strategy="mean"))])
    oof_dummy = _cv_oof_predict(dummy_pipe, X_pre, y_reg_pre, splits_pre)
    hold_dummy, _ = _temporal_eval(dummy_pipe, X_full, y_reg, is_live)
    reg_results.append(
        {
            "name": "Baseline0_DummyMean",
            "params": {},
            "cv": compute_regression_metrics(y_reg_pre, oof_dummy),
            "holdout_2026": hold_dummy,
        }
    )

    # Baseline 1: Public Consensus (vote_average + log_vote_count + release_year)
    cons_cols = ["vote_average", "log_vote_count", "release_year"]
    cons_pipe = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        (
                            "num",
                            Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                            cons_cols,
                        )
                    ]
                ),
            ),
            ("model", Ridge(alpha=1.0)),
        ]
    )
    oof_cons = _cv_oof_predict(cons_pipe, X_pre, y_reg_pre, splits_pre)
    hold_cons, _ = _temporal_eval(cons_pipe, X_full, y_reg, is_live)
    reg_results.append(
        {
            "name": "Baseline1_PublicConsensus",
            "params": {"alpha": 1.0},
            "cv": compute_regression_metrics(y_reg_pre, oof_cons),
            "holdout_2026": hold_cons,
        }
    )

    # Model R1: Ridge grid
    best_ridge_score = float("inf")
    best_ridge: tuple[str, Any, dict[str, Any], np.ndarray] | None = None
    pca_grid = [16, 32] if include_taste_vectors else [0]
    knn_grid = [15, 25] if include_taste_knn else [20]
    for pca_dim in pca_grid:
        for knn_k in knn_grid:
            for alpha in [10.0, 30.0, 100.0, 300.0]:
                pipe = _make_reg_pipeline(
                    Ridge(alpha=alpha),
                    emb_dim,
                    pca_dim=pca_dim,
                    random_seed=cfg.random_seed,
                    include_probes=include_probes,
                    include_taste_vectors=include_taste_vectors,
                    include_taste_knn=include_taste_knn,
                    knn_k=knn_k,
                )
                oof = _cv_oof_predict(pipe, X_pre, y_reg_pre, splits_pre)
                rmse = float(root_mean_squared_error(y_reg_pre, oof))
                if rmse < best_ridge_score:
                    best_ridge_score = rmse
                    best_ridge = (
                        "R1_Ridge",
                        pipe,
                        {"pca_dim": pca_dim, "knn_k": knn_k, "alpha": alpha},
                        oof,
                    )
    assert best_ridge is not None
    hold_r1, hold_r1_preds = _temporal_eval(best_ridge[1], X_full, y_reg, is_live)
    reg_results.append(
        {
            "name": best_ridge[0],
            "params": best_ridge[2],
            "cv": compute_regression_metrics(y_reg_pre, best_ridge[3]),
            "holdout_2026": hold_r1,
        }
    )
    reg_candidates[best_ridge[0]] = (best_ridge[1], best_ridge[3], hold_r1_preds)

    # Model R2: HuberRegressor grid
    best_huber_score = float("inf")
    best_huber: tuple[str, Any, dict[str, Any], np.ndarray] | None = None
    huber_pca = 16 if include_taste_vectors else 0
    for eps in [1.2, 1.35]:
        for alpha in [0.1, 1.0, 10.0]:
            pipe = _make_reg_pipeline(
                HuberRegressor(epsilon=eps, alpha=alpha, max_iter=1000),
                emb_dim,
                pca_dim=huber_pca,
                random_seed=cfg.random_seed,
                include_probes=include_probes,
                include_taste_vectors=include_taste_vectors,
                include_taste_knn=include_taste_knn,
                knn_k=20,
            )
            oof = _cv_oof_predict(pipe, X_pre, y_reg_pre, splits_pre)
            rmse = float(root_mean_squared_error(y_reg_pre, oof))
            if rmse < best_huber_score:
                best_huber_score = rmse
                best_huber = (
                    "R2_Huber",
                    pipe,
                    {"pca_dim": huber_pca, "epsilon": eps, "alpha": alpha},
                    oof,
                )
    assert best_huber is not None
    hold_r2, hold_r2_preds = _temporal_eval(best_huber[1], X_full, y_reg, is_live)
    reg_results.append(
        {
            "name": best_huber[0],
            "params": best_huber[2],
            "cv": compute_regression_metrics(y_reg_pre, best_huber[3]),
            "holdout_2026": hold_r2,
        }
    )
    reg_candidates[best_huber[0]] = (best_huber[1], best_huber[3], hold_r2_preds)

    # Model R3: ElasticNet grid
    best_en_score = float("inf")
    best_en: tuple[str, Any, dict[str, Any], np.ndarray] | None = None
    en_pca = 24 if include_taste_vectors else 0
    for alpha in [0.005, 0.02, 0.05]:
        for l1_ratio in [0.2, 0.5, 0.8]:
            pipe = _make_reg_pipeline(
                ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=5000, random_state=cfg.random_seed),
                emb_dim,
                pca_dim=en_pca,
                random_seed=cfg.random_seed,
                include_probes=include_probes,
                include_taste_vectors=include_taste_vectors,
                include_taste_knn=include_taste_knn,
                knn_k=20,
            )
            oof = _cv_oof_predict(pipe, X_pre, y_reg_pre, splits_pre)
            rmse = float(root_mean_squared_error(y_reg_pre, oof))
            if rmse < best_en_score:
                best_en_score = rmse
                best_en = (
                    "R3_ElasticNet",
                    pipe,
                    {"pca_dim": en_pca, "alpha": alpha, "l1_ratio": l1_ratio},
                    oof,
                )
    assert best_en is not None
    hold_r3, hold_r3_preds = _temporal_eval(best_en[1], X_full, y_reg, is_live)
    reg_results.append(
        {
            "name": best_en[0],
            "params": best_en[2],
            "cv": compute_regression_metrics(y_reg_pre, best_en[3]),
            "holdout_2026": hold_r3,
        }
    )
    reg_candidates[best_en[0]] = (best_en[1], best_en[3], hold_r3_preds)

    # Model R4: LGBMRegressor grid (includes Huber objective for left-skewed star ratings)
    best_lgb_score = float("inf")
    best_lgb: tuple[str, Any, dict[str, Any], np.ndarray] | None = None
    lgb_pca = 16 if include_taste_vectors else 0
    for objective in ["regression", "huber"]:
        for max_depth in [3, 4]:
            for num_leaves in [7, 12]:
                for min_child in [20, 35]:
                    for reg_lam in [5.0, 20.0]:
                        lgbm = LGBMRegressor(
                            objective=objective,
                            max_depth=max_depth,
                            num_leaves=num_leaves,
                            min_child_samples=min_child,
                            learning_rate=0.03,
                            n_estimators=250,
                            subsample=0.8,
                            subsample_freq=1,
                            colsample_bytree=0.5,
                            reg_alpha=1.0,
                            reg_lambda=reg_lam,
                            random_state=cfg.random_seed,
                            verbose=-1,
                        )
                        pipe = _make_reg_pipeline(
                            lgbm,
                            emb_dim,
                            pca_dim=lgb_pca,
                            random_seed=cfg.random_seed,
                            include_probes=include_probes,
                            include_taste_vectors=include_taste_vectors,
                            include_taste_knn=include_taste_knn,
                            knn_k=20,
                        )
                        oof = _cv_oof_predict(pipe, X_pre, y_reg_pre, splits_pre)
                        rmse = float(root_mean_squared_error(y_reg_pre, oof))
                        if rmse < best_lgb_score:
                            best_lgb_score = rmse
                            best_lgb = (
                                "R4_LightGBM",
                                pipe,
                                {
                                    "objective": objective,
                                    "pca_dim": lgb_pca,
                                    "max_depth": max_depth,
                                    "num_leaves": num_leaves,
                                    "min_child_samples": min_child,
                                    "reg_lambda": reg_lam,
                                },
                                oof,
                            )
    assert best_lgb is not None
    hold_r4, hold_r4_preds = _temporal_eval(best_lgb[1], X_full, y_reg, is_live)
    reg_results.append(
        {
            "name": best_lgb[0],
            "params": best_lgb[2],
            "cv": compute_regression_metrics(y_reg_pre, best_lgb[3]),
            "holdout_2026": hold_r4,
        }
    )
    reg_candidates[best_lgb[0]] = (best_lgb[1], best_lgb[3], hold_r4_preds)

    # Model R5: Nested-OOF Weighted Blend between best linear & LightGBM
    linear_names = ["R1_Ridge", "R2_Huber", "R3_ElasticNet"]
    best_lin_name = min(
        linear_names,
        key=lambda n: float(root_mean_squared_error(y_reg_pre, reg_candidates[n][1])),
    )
    lin_pipe, oof_lin, _ = reg_candidates[best_lin_name]
    lgb_pipe, oof_lgb, _ = reg_candidates["R4_LightGBM"]

    oof_blend = np.zeros_like(oof_lin)
    for tr, va in splits_pre:
        fold_opt = minimize_scalar(
            lambda w: float(root_mean_squared_error(y_reg_pre[tr], w * oof_lin[tr] + (1.0 - w) * oof_lgb[tr])),
            bounds=(0.0, 1.0),
            method="bounded",
        )
        w_fold = float(fold_opt.x)
        oof_blend[va] = w_fold * oof_lin[va] + (1.0 - w_fold) * oof_lgb[va]

    res_opt = minimize_scalar(
        lambda w: float(root_mean_squared_error(y_reg_pre, w * oof_lin + (1.0 - w) * oof_lgb)),
        bounds=(0.0, 1.0),
        method="bounded",
    )
    best_w = float(res_opt.x)
    blend_pipe = WeightedBlendRegressor(lin_pipe, lgb_pipe, weight_a=best_w)
    hold_blend, hold_blend_preds = _temporal_eval(blend_pipe, X_full, y_reg, is_live)
    reg_results.append(
        {
            "name": "R5_OOFBlend",
            "params": {"linear_model": best_lin_name, "weight_linear": round(best_w, 4)},
            "cv": compute_regression_metrics(y_reg_pre, oof_blend),
            "holdout_2026": hold_blend,
        }
    )
    reg_candidates["R5_OOFBlend"] = (blend_pipe, oof_blend, hold_blend_preds)

    # Select winning regressor (lowest pre-2026 CV RMSE)
    winner_reg_entry = min(
        [r for r in reg_results if not r["name"].startswith("Baseline")],
        key=lambda r: r["cv"]["rmse"],
    )
    winner_reg_name = winner_reg_entry["name"]
    winner_reg_pipe, winner_reg_oof, winner_reg_hold_preds = reg_candidates[winner_reg_name]
    recency_weight_live = 1.5
    sample_weights_full = np.where(is_live, recency_weight_live, 1.0)
    X_full_aug, y_reg_aug, sw_reg_aug = _augment_missing_external(
        X_full, y_reg, sample_weight=sample_weights_full, frac=0.15, seed=cfg.random_seed
    )
    winner_reg_fitted = _fit_with_weight(winner_reg_pipe, X_full_aug, y_reg_aug, sw_reg_aug)
    joblib.dump(winner_reg_fitted, paths["reg_model"])

    # Elite Classifiers (tuned strictly on pre-2026 CV)
    clf_results: list[dict[str, Any]] = []
    clf_candidates: dict[str, tuple[Any, np.ndarray, np.ndarray]] = {}

    clf_pca = 24 if include_taste_vectors else 0
    clf_rec_pca = 16 if include_taste_vectors else 0

    best_lr_pr = -1.0
    best_lr: tuple[str, Any, dict[str, Any], np.ndarray] | None = None
    for c_val in [0.05, 0.2, 1.0]:
        base_lr = SampleWeightPipeline(
            [
                (
                    "prep",
                    make_preprocessor(
                        emb_dim=emb_dim,
                        pca_dim=clf_pca,
                        rec_pca_dim=clf_rec_pca,
                        random_seed=cfg.random_seed,
                        include_probes=include_probes,
                        include_taste_vectors=include_taste_vectors,
                        include_taste_knn=include_taste_knn,
                        knn_k=20,
                    ),
                ),
                ("model", LogisticRegression(C=c_val, class_weight="balanced", max_iter=2000)),
            ]
        )
        cal_lr = CalibratedClassifierCV(base_lr, method="sigmoid", cv=5)
        oof_p = _cv_oof_predict(cal_lr, X_pre, y_clf_pre, splits_pre, is_clf=True)
        pr = float(average_precision_score(y_clf_pre, oof_p))
        if pr > best_lr_pr:
            best_lr_pr = pr
            best_lr = ("C1_LogisticCalibrated", cal_lr, {"C": c_val}, oof_p)
    assert best_lr is not None
    hold_c1, hold_c1_preds = _temporal_eval(best_lr[1], X_full, y_clf, is_live, is_clf=True)
    clf_results.append(
        {
            "name": best_lr[0],
            "params": best_lr[2],
            "cv": compute_classification_metrics(y_clf_pre, best_lr[3]),
            "holdout_2026": hold_c1,
        }
    )
    clf_candidates[best_lr[0]] = (best_lr[1], best_lr[3], hold_c1_preds)

    pos_weight = float((len(y_clf_pre) - y_clf_pre.sum()) / max(1, y_clf_pre.sum()))
    base_lgb_clf = SampleWeightPipeline(
        [
            (
                "prep",
                make_preprocessor(
                    emb_dim=emb_dim,
                    pca_dim=clf_pca,
                    rec_pca_dim=clf_rec_pca,
                    random_seed=cfg.random_seed,
                    include_probes=include_probes,
                    include_taste_vectors=include_taste_vectors,
                    include_taste_knn=include_taste_knn,
                    knn_k=20,
                ),
            ),
            (
                "model",
                LGBMClassifier(
                    max_depth=3,
                    num_leaves=7,
                    min_child_samples=25,
                    scale_pos_weight=pos_weight,
                    learning_rate=0.03,
                    n_estimators=200,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.5,
                    reg_alpha=1.0,
                    reg_lambda=10.0,
                    random_state=cfg.random_seed,
                    verbose=-1,
                ),
            ),
        ]
    )
    cal_lgb = CalibratedClassifierCV(base_lgb_clf, method="sigmoid", cv=5)
    oof_c2 = _cv_oof_predict(cal_lgb, X_pre, y_clf_pre, splits_pre, is_clf=True)
    hold_c2, hold_c2_preds = _temporal_eval(cal_lgb, X_full, y_clf, is_live, is_clf=True)
    clf_results.append(
        {
            "name": "C2_LGBMCalibrated",
            "params": {"max_depth": 3, "min_child_samples": 25, "scale_pos_weight": round(pos_weight, 2)},
            "cv": compute_classification_metrics(y_clf_pre, oof_c2),
            "holdout_2026": hold_c2,
        }
    )
    clf_candidates["C2_LGBMCalibrated"] = (cal_lgb, oof_c2, hold_c2_preds)

    winner_clf_entry = max(clf_results, key=lambda c: c["cv"]["pr_auc"])
    winner_clf_name = winner_clf_entry["name"]
    winner_clf_pipe, winner_clf_oof, winner_clf_hold_preds = clf_candidates[winner_clf_name]
    X_clf_aug, y_clf_aug, sw_clf_aug = _augment_missing_external(
        X_full, y_clf, sample_weight=sample_weights_full, frac=0.15, seed=cfg.random_seed + 7
    )
    winner_clf_fitted = _fit_with_weight(winner_clf_pipe, X_clf_aug, y_clf_aug, sw_clf_aug)
    joblib.dump(winner_clf_fitted, paths["clf_model"])

    ranking_opt = optimize_ranking_weight(
        y_reg_pre,
        winner_reg_oof,
        winner_clf_oof,
        splits_pre,
        y_reg[live_idx],
        winner_reg_hold_preds,
        winner_clf_hold_preds,
    )

    # Obscure-film backtest (<1500 TMDB votes) on pre-2026 OOF predictions
    vote_counts = pd.to_numeric(ratings_df["vote_count"], errors="coerce").fillna(0.0).to_numpy()
    obscure_bt = evaluate_obscure_backtest(vote_counts[pre_idx], y_reg_pre, winner_reg_oof)

    # Save honest out-of-sample predictions (pre-2026 OOF + untouched 2026 temporal holdout)
    oof_reg_all = np.zeros(len(ratings_df), dtype=np.float64)
    oof_reg_all[pre_idx] = winner_reg_oof
    oof_reg_all[live_idx] = winner_reg_hold_preds

    oof_clf_all = np.zeros(len(ratings_df), dtype=np.float64)
    oof_clf_all[pre_idx] = winner_clf_oof
    oof_clf_all[live_idx] = winner_clf_hold_preds

    # Fixed-reference score statistics so composite scores are directly comparable across batches & pages
    oof_logit_clf = logit(np.clip(oof_clf_all, 1e-4, 1.0 - 1e-4))
    score_reference = {
        "pred_mean": round(float(np.mean(oof_reg_all)), 5),
        "pred_std": round(max(float(np.std(oof_reg_all)), 0.05), 5),
        "logit_mean": round(float(np.mean(oof_logit_clf)), 5),
        "logit_std": round(max(float(np.std(oof_logit_clf)), 0.1), 5),
    }

    oof_df = ratings_df[
        ["Name", "Year", "Rating", "is_elite", "is_live_2026", "genres", "original_language"]
    ].copy()
    oof_df["pred_rating_oof"] = oof_reg_all
    oof_df["p_elite_oof"] = oof_clf_all
    oof_df.to_parquet(paths["oof"], index=False)

    # Extract taste polarity & cluster summaries for the unified model
    cluster_summary = _summarize_datadriven_clusters(winner_reg_fitted, X_full, ratings_df)
    if cluster_summary:
        Path(paths["clusters"]).write_text(
            json.dumps(cluster_summary, indent=2), encoding="utf-8"
        )

    # Also build plain-English Movie + TV Taste DNA profile for immediate UI use
    try:
        from src.taste_dna import build_taste_dna

        build_taste_dna(cfg, mode=mode, force=True)
    except Exception:
        pass

    n_tv_train = int((ratings_df["media_type"] == "tv").sum()) if "media_type" in ratings_df.columns else 0
    comparison = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "unified_features": True,
        "include_probes": include_probes,
        "n_samples": int(len(ratings_df)),
        "n_pre2026": int(len(pre_idx)),
        "n_live_2026": int(len(live_idx)),
        "n_tv_train": n_tv_train,
        "winner_regressor": winner_reg_name,
        "winner_classifier": winner_clf_name,
        "recency_weight_live": recency_weight_live,
        "ranking_optimization": ranking_opt,
        "obscure_backtest": obscure_bt,
        "score_reference": score_reference,
        "regression_models": reg_results,
        "classification_models": clf_results,
    }
    Path(paths["comparison"]).write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )
    Path(paths["metadata"]).write_text(
        json.dumps(
            {
                "trained_at": comparison["generated_at"],
                "mode": mode,
                "unified_features": True,
                "include_probes": include_probes,
                "n_samples": int(len(ratings_df)),
                "n_tv_train": n_tv_train,
                "recency_weight_live": recency_weight_live,
                "ranking_weight_reg": ranking_opt["ranking_weight_reg"],
                "ranking_optimization": ranking_opt,
                "score_reference": score_reference,
                "winner_regressor": winner_reg_name,
                "winner_classifier": winner_clf_name,
                "cv_reg": winner_reg_entry["cv"],
                "holdout_reg": winner_reg_entry["holdout_2026"],
                "cv_clf": winner_clf_entry["cv"],
                "holdout_clf": winner_clf_entry["holdout_2026"],
                "obscure_backtest": obscure_bt,
                "embedding_model": cfg.embedding_model,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return comparison
