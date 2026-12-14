# Implementation Plan: Personalized Letterboxd Taste Model & Series Recommender

## 1. Objective & Scope
Build an end-to-end, reproducible Python ML pipeline that trains a personalized film rating & "elite pick" model on the user's Letterboxd export, validates it against both stratified cross-validation and a strict temporal holdout, generates interpretability diagnostics, and scores both:
1. Unwatched films in `watchlist.csv` (123 titles).
2. Unseen TV series discovered via TMDB (cross-domain transfer using shared TMDB metadata + semantic text embeddings).

### Ground-Truth Dataset Summary (Verified)
- **Source directory:** `/Users/aamanbicky/Downloads/letterboxd-aamanbicky-2026-12-13-11-46-utc`
- **Input files:**
  - `ratings.csv`: **1,167 rows** (`Date, Name, Year, Letterboxd URI, Rating`) — primary labeled dataset.
  - `watched.csv`: **1,378 rows** (`Date, Name, Year, Letterboxd URI`) — full exclusion set for recommendations.
  - `watchlist.csv`: **123 rows** (`Date, Name, Year, Letterboxd URI`) — film inference target.
  - `likes/films.csv`: **17 rows** (`Date, Name, Year, Letterboxd URI`) — high-conviction positive signal.
  - `reviews.csv`: **12 rows** — too sparse for NLP training; ignore as model features.
  - `diary.csv`: **6 rows** — ignore as model features.
- **Verified Target Distribution (`ratings.csv`, $n = 1,167$):**
  - Mean: `3.619`, Median: `4.00`, Mode: `4.0` (`496` films, `42.5%`), Std Dev: `0.724`, IQR: `1.00` (`Q1=3.0, Q3=4.0`).
  - Skewness: `-0.924` (left-skewed; only `86` films / `7.4%` are `<= 2.5★`), Excess Kurtosis: `1.686`.
  - Elite tier: `37` films (`3.2%`) at `5.0★`; `116` films (`9.9%`) at `4.5★` (`153` films / `13.1%` at `>= 4.5★`).
  - Integer-anchoring bias: `875` whole-star ratings (`75.0%`) vs. `292` half-star ratings (`25.0%`).
  - Release year span: `1933–2026`, median `2014`, Pearson $r(\text{Year}, \text{Rating}) = -0.1072$ ($p = 2.34 \times 10^{-4}$).
  - **Temporal Regime Split:**
    - `2025` backfill (`Date < 2026-01-01`, $n = 1,067$): mean `3.636`, median `4.0`, half-star rate `24.5%`.
    - `2026` live watches (`Date >= 2026-01-01`, $n = 100$): mean `3.435`, median `3.5`, half-star rate `31.0%` (Welch $t = 2.632$).
  - **Mixed media edge case:** `ratings.csv` and `watched.csv` contain TV miniseries and anthology episodes (e.g., *Chernobyl*, *The Haunting of Hill House*, *The Penguin*, *BEEF*, *Loki*, *Devs*, *Midnight Mass*, *Mare of Easttown*, *Black Mirror: White Christmas*, *Love, Death & Robots: The Witness*, *Sherlock: The Abominable Bride*). The TMDB enrichment step **must** handle movie-to-TV fallback and colon-delimited anthology episode titles.

---

## 2. Project Directory Layout
Create a dedicated project directory (either inside a subfolder `letterboxd_ml/` here or in the user's preferred code workspace, referencing the CSV directory via `LETTERBOXD_DIR` in `.env`):

```text
letterboxd_ml/
├── pyproject.toml
├── .env.example
├── .gitignore
├── README.md
├── data/
│   ├── raw/                          # Optional symlink or path configured via LETTERBOXD_DIR
│   ├── letterboxd_master.parquet     # Cleaned & merged Letterboxd tables
│   ├── tmdb_cache.jsonl              # Resumable per-title TMDB lookup cache
│   ├── tmdb_enriched.parquet         # Joined ratings + TMDB metadata
│   ├── tmdb_watchlist.parquet        # Enriched watchlist.csv
│   ├── tmdb_tv_candidates.parquet    # Candidate TV series pool from TMDB /discover/tv
│   ├── embeddings_ratings.npy        # Cached dense embeddings (N x 384)
│   ├── embeddings_watchlist.npy      # Cached watchlist embeddings
│   └── embeddings_tv.npy             # Cached TV candidate embeddings
├── models/
│   ├── reg_best.joblib               # Winning regression Pipeline
│   ├── clf_elite_best.joblib         # Winning calibrated elite classifier Pipeline
│   └── metadata.json                 # Training timestamp, feature schema, CV scores
├── outputs/
│   ├── unmatched_titles.csv          # Any Letterboxd titles that failed TMDB matching
│   ├── model_comparison.json         # Full CV + 2026 temporal holdout metrics table
│   ├── error_audit.csv               # Top 20 over-predicted & 20 under-predicted films
│   ├── watchlist_ranked.csv          # All 123 watchlist films ranked with explanations
│   ├── series_recommendations.csv    # Ranked unseen TV series with explanations
│   ├── report.md                     # Human-readable executive summary of results
│   └── plots/
│       ├── 01_pred_vs_actual.png
│       ├── 02_residuals_by_rating.png
│       ├── 03_calibration_curve.png
│       └── 04_feature_importance.png
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── ingest.py
│   ├── enrich_tmdb.py
│   ├── features.py
│   ├── train.py
│   ├── diagnostics.py
│   ├── recommend.py
│   └── cli.py
└── tests/
    ├── test_ingest.py
    ├── test_enrich_matching.py
    ├── test_features_no_leakage.py
    └── test_recommend_dedup.py
```

---

## 3. Environment & Dependencies

### Python & Packages (`pyproject.toml`)
- **Python:** `>=3.11`
- **Core dependencies:**
  - `pandas>=2.2`, `numpy>=1.26`, `pyarrow>=15.0`
  - `scikit-learn>=1.5`, `lightgbm>=4.3`, `scipy>=1.13`, `joblib>=1.4`
  - `sentence-transformers>=3.0`, `torch>=2.2` (supports Apple Silicon `mps` with automatic `cpu` fallback)
  - `requests>=2.31`, `tenacity>=8.2`, `rapidfuzz>=3.6`, `python-dotenv>=1.0`
  - `matplotlib>=3.8`, `seaborn>=0.13`, `shap>=0.45`
  - `typer>=0.12`, `rich>=13.7`
- **Dev dependencies:** `pytest>=8.0`, `ruff>=0.4`

### `.env.example`
```dotenv
LETTERBOXD_DIR=/Users/aamanbicky/Downloads/letterboxd-aamanbicky-2026-12-13-11-46-utc
TMDB_API_KEY=your_tmdb_v3_api_key_here
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RANDOM_SEED=42
```

---

## 4. Detailed Module Specifications

### 4.1 `src/config.py`
- Load `.env` via `python-dotenv`.
- Expose a frozen `Settings` dataclass containing:
  - `letterboxd_dir: Path`, `data_dir: Path`, `models_dir: Path`, `outputs_dir: Path`, `plots_dir: Path`
  - `tmdb_api_key: str`, `tmdb_base_url: str = "https://api.themoviedb.org/3"`
  - `embedding_model: str = "BAAI/bge-small-en-v1.5"`
  - `random_seed: int = 42`
  - `elite_threshold: float = 4.5`
  - `temporal_cutoff: str = "2026-01-01"`
- Helper `ensure_dirs()` to create `data/`, `models/`, `outputs/`, `outputs/plots/`.

### 4.2 `src/ingest.py`
**Purpose:** Parse, clean, normalize, and merge the Letterboxd CSVs into a canonical master dataset.

**Exact Logic:**
1. Read `ratings.csv`, `watched.csv`, `watchlist.csv`, and `likes/films.csv` with UTF-8 encoding (`utf-8-sig` safe).
2. Add `norm_title` via a deterministic normalizer:
   - Unicode `NFKC` normalization, strip diacritics via `unicodedata.normalize("NFKD", ...)` for matching keys (keep original `Name` for display).
   - Replace en-dashes/em-dashes (`–`, `—`) with `-`, collapse whitespace, lowercase, strip punctuation for fuzzy comparison.
3. Parse `Date` to ISO `datetime64[ns]`, `Year` to nullable `Int64`, `Rating` to `float64`.
4. Left-join `likes/films.csv` on `Letterboxd URI` (fallback `(norm_title, Year)`) to create boolean `is_liked`.
5. Create derived columns on `ratings`:
   - `is_live_2026: bool = Date >= '2026-01-01'`
   - `is_elite: int = ((Rating >= 4.5) | is_liked).astype(int)`
   - `rating_bin: str` for stratified CV: `<=2.5`, `3.0`, `3.5`, `4.0`, `>=4.5` (ensuring every bin has enough samples across 5 folds; `<=2.5` has 86 samples, `>=4.5` has 153 samples).
6. Deduplicate by `Letterboxd URI` (keeping latest `Date` if duplicates exist).
7. Save `data/letterboxd_master.parquet` and return `(ratings_df, watched_df, watchlist_df)`.

### 4.3 `src/enrich_tmdb.py`
**Purpose:** Fetch rich metadata from TMDB for every title in `ratings.csv` and `watchlist.csv` with high match accuracy, zero redundant API calls, and resumable caching.

**Matching Algorithm (per row `(Name, Year, Letterboxd URI)`):**
1. **Cache check:** If `Letterboxd URI` exists in `data/tmdb_cache.jsonl` with `status == "matched"`, skip API call.
2. **Pass 1 — Movie exact/near-year search:**
   - Call `GET /search/movie?query={Name}&year={Year}`.
   - Score candidates using `0.7 * rapidfuzz.fuzz.token_sort_ratio(norm_query, norm_candidate) + 0.3 * year_proximity_score` (where exact year = 100, ±1 year = 80, ±2 years = 40, else 0; tie-break by `log1p(popularity)`).
   - Accept if best score >= 82.
3. **Pass 2 — Movie relaxed search (no year filter):**
   - Call `GET /search/movie?query={Name}` (handles Letterboxd festival release year vs. TMDB theatrical release year discrepancies, often ±1–2 years).
   - Accept if title similarity >= 88 and `|year_diff| <= 2`.
4. **Pass 3 — TV series fallback:**
   - Call `GET /search/tv?query={Name}&first_air_date_year={Year}` (and relaxed without year if empty).
   - Handles *Chernobyl*, *The Haunting of Hill House*, *The Penguin*, *BEEF*, *Loki*, *Devs*, *Midnight Mass*, *Mare of Easttown*, etc.
5. **Pass 4 — Anthology/episode colon-split fallback:**
   - If `":"` in `Name` and Passes 1–3 failed (e.g., *Black Mirror: White Christmas*, *Love, Death & Robots: The Witness*, *Sherlock: The Abominable Bride*), search `/search/tv` using the prefix before `":"` and flag `match_method = "tv_series_prefix"`.
6. **Detail hydration:**
   - For movies: `GET /movie/{tmdb_id}?append_to_response=credits,keywords`.
   - For TV: `GET /tv/{tmdb_id}?append_to_response=credits,keywords`.
   - Extract unified schema:
     ```python
     {
       "letterboxd_uri": str,
       "tmdb_id": int,
       "media_type": "movie" | "tv",
       "tmdb_title": str,
       "original_title": str,
       "release_year": int | None,
       "runtime_min": float | None,          # For TV: mean(episode_run_time) or None
       "genres": list[str],                  # e.g. ["Science Fiction", "Thriller"]
       "keywords": list[str],                # Up to 20 TMDB keywords
       "overview": str,
       "tagline": str,
       "directors": list[str],               # Movie: crew job=="Director"; TV: created_by names
       "writers": list[str],                 # Movie: crew job in ("Writer", "Screenplay")
       "top_cast": list[str],                # Top 5 billed cast names
       "original_language": str,             # ISO 639-1 (en, hi, ko, ja, etc.)
       "production_countries": list[str],    # ISO 3166-1 (US, IN, GB, KR, JP, etc.)
       "production_companies": list[str],    # Top 3 studio names
       "vote_average": float | None,
       "vote_count": int | None,
       "popularity": float | None,
       "budget": int | None,
       "revenue": int | None,
       "match_confidence": float,
       "match_method": str
     }
     ```
7. **Reliability & Rate Limiting:**
   - Use `requests.Session()` with `tenacity` retry on HTTP 429 / 500 / 502 / 503 / 504 (exponential backoff, max 5 attempts).
   - Throttle to `<= 30 req/s` (TMDB allows ~40–50/s).
   - Append every processed record immediately to `data/tmdb_cache.jsonl` so crashes resume cleanly.
   - Write all misses (`status == "unmatched"`) to `outputs/unmatched_titles.csv`.
   - Write merged result to `data/tmdb_enriched.parquet` and `data/tmdb_watchlist.parquet`.

### 4.4 `src/features.py`
**Purpose:** Build a unified, leak-free feature representation shared identically across films and TV series.

**1. Cached Dense Text Embeddings (`compute_or_load_embeddings`):**
- Construct a clean semantic document per item:
  ```text
  {tmdb_title} ({release_year}). Genres: {genres_csv}. Directed by: {directors_csv}. Keywords: {keywords_csv}. {tagline} {overview}
  ```
- Encode using `SentenceTransformer(settings.embedding_model)` with `normalize_embeddings=True`, `batch_size=64`.
- Cache to `data/embeddings_ratings.npy` (and corresponding `embeddings_watchlist.npy`, `embeddings_tv.npy`) keyed by a sidecar ID list so repeated training runs skip GPU/CPU encoding completely.

**2. Structured Tabular & Multi-Hot Features (`build_tabular_dataframe`):**
- **Numeric:**
  - `release_year` (imputed with median)
  - `film_age = 2026 - release_year`
  - `runtime_min` (clipped `[20, 240]`, median-imputed + `runtime_missing` binary flag)
  - `vote_average` (TMDB public rating)
  - `log_vote_count = np.log1p(vote_count)`
  - `log_popularity = np.log1p(popularity)`
  - `bayesian_tmdb_score = (vote_count * vote_average + 500 * 6.5) / (vote_count + 500)`
  - `is_tv_format` (`1` if `media_type == "tv"` else `0`)
  - `num_genres`, `num_keywords`, `overview_len`
- **Multi-Hot Genres (canonicalized across Movie & TV):**
  - Map TMDB TV composite genres to movie equivalents before encoding so TV inference matches film weights:
    - `"Sci-Fi & Fantasy"` -> `["Science Fiction", "Fantasy"]`
    - `"Action & Adventure"` -> `["Action", "Adventure"]`
    - `"War & Politics"` -> `["War", "Drama"]`
  - Encode fixed vocabulary of the 19 standard TMDB movie genres.
- **Language & Country Buckets:**
  - One-hot `original_language` for top languages (`en`, `hi`, `ko`, `ja`, `fr`, `es`, `de`, `other`).
  - Multi-hot `production_countries` for (`US`, `IN`, `GB`, `KR`, `JP`, `FR`, `CA`, `DE`, `other`).
- **Creator & Keyword Affinity (Strictly Leak-Free):**
  - Implement a custom `sklearn` `BaseEstimator, TransformerMixin` (`SmoothedTargetEncoder`) for `directors` and `keywords` (multi-label):
    - Inside `fit(X_train, y_train)` ONLY, compute smoothed mean target per director/keyword:
      $$\text{enc}(k) = \frac{\sum_{i \in S_k} y_i + m \cdot \bar{y}_{\text{train}}}{|S_k| + m}$$
      with smoothing weight $m = 5.0$ (prevents overfitting single-film directors).
    - Inside `transform(X)`, average encoded values across a title's directors (or keywords), defaulting to $\bar{y}_{\text{train}}$ for unseen entities.
    - This guarantees **zero target leakage** across CV folds and temporal splits.

**3. Unified `sklearn` Pipeline Assembly:**
- `ColumnTransformer` combining:
  - `("emb", Pipeline([("pca", PCA(n_components=pca_dim, random_state=42)), ("scale", StandardScaler())]), emb_cols)`
  - `("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num_cols)`
  - `("cat", "passthrough", binary_genre_lang_country_cols)`
  - `("te_dir", SmoothedTargetEncoder(col="directors", m=5.0), ["directors"])`
  - `("te_kw", SmoothedTargetEncoder(col="keywords", m=10.0), ["keywords"])`

### 4.5 `src/train.py`
**Purpose:** Rigorously benchmark baselines, regression models, and elite-pick classifiers under both CV and temporal holdout, then persist the winners.

**Validation Splits:**
1. **5-Fold Stratified K-Fold** on `rating_bin` (`random_state=42`, `shuffle=True`) over all matched `ratings.csv` rows.
2. **Temporal Holdout Split:**
   - Train: `is_live_2026 == False` (2025 backfill, $n \approx 1,067$)
   - Test: `is_live_2026 == True` (2026 live watches, $n \approx 100$)
   - Also compute a **bias-adjusted RMSE** on the 2026 holdout (subtracting `-0.20` calibration offset) to separate ranking accuracy from the known backfill-vs-live rating shift.

**Models to Train & Tune:**
1. **Baseline 0 (Dummy):** Predict training mean (`RMSE ≈ 0.72`).
2. **Baseline 1 (Public Consensus):** `Ridge(alpha=1.0)` on `["vote_average", "log_vote_count", "release_year"]` only.
3. **Model R1 — `Ridge`:** Grid over `pca_dim in [16, 32, 48, 64]` and `alpha in [1.0, 10.0, 30.0, 100.0, 300.0]`.
4. **Model R2 — `HuberRegressor`:** Grid over `pca_dim in [16, 32, 48]`, `epsilon in [1.2, 1.35]`, `alpha in [0.1, 1.0, 10.0]` (specifically designed to resist leverage from the 0.5★–1.5★ left tail).
5. **Model R3 — `ElasticNet`:** Grid over `alpha in [0.005, 0.02, 0.05]`, `l1_ratio in [0.2, 0.5, 0.8]`.
6. **Model R4 — `LGBMRegressor`:** Conservative shallow trees to avoid overfitting at $n \approx 1,100$:
   - `max_depth in [3, 4]`, `num_leaves in [7, 12]`, `min_child_samples in [20, 35]`, `learning_rate=0.03`, `n_estimators=250`, `subsample=0.8`, `colsample_bytree=0.7`, `reg_lambda in [5.0, 20.0]`.
7. **Model R5 — OOF-Weighted Blend:** Optimize $w \in [0, 1]$ on OOF predictions for `w * pred_best_linear + (1 - w) * pred_lgbm`.
8. **Elite Classifiers (`is_elite` target: `Rating >= 4.5` or `is_liked`):**
   - **Model C1:** `LogisticRegression(C in [0.05, 0.2, 1.0], class_weight="balanced")` wrapped in `CalibratedClassifierCV(method="sigmoid", cv=5)`.
   - **Model C2:** Shallow `LGBMClassifier` (`max_depth=3`, `min_child_samples=25`, `scale_pos_weight`) wrapped in `CalibratedClassifierCV(method="sigmoid", cv=5)`.

**Metrics Computed for Every Model (5-fold OOF + 2026 Holdout):**
- Regression: `rmse`, `mae`, `r2`, `spearman_rho`, `kendall_tau`, `ndcg_at_20` (on relevance `Rating`).
- Classification: `roc_auc`, `pr_auc`, `brier_score`, `precision_at_20`, `recall_at_50`.
- Save all results to `outputs/model_comparison.json`.
- Refit the winning regressor (lowest CV RMSE / highest Spearman $\rho$) and winning classifier (highest CV PR-AUC / ROC-AUC) on 100% of matched `ratings.csv` and save to `models/reg_best.joblib` and `models/clf_elite_best.joblib`.

### 4.6 `src/diagnostics.py`
**Purpose:** Produce visual and tabular proof of model behavior and taste drivers.
1. `outputs/plots/01_pred_vs_actual.png` — Scatter plot of OOF predicted vs. actual ratings (color-coded by 2025 backfill vs. 2026 live), with diagonal $y=x$ line and annotated RMSE / Spearman $\rho$.
2. `outputs/plots/02_residuals_by_rating.png` — Boxplot of `(pred - actual)` grouped by true star rating (`0.5` to `5.0`) to inspect integer-anchoring and left-tail bias.
3. `outputs/plots/03_calibration_curve.png` — Reliability diagram for `clf_elite_best` (`P(4.5★+)` vs. observed empirical frequency).
4. `outputs/plots/04_feature_importance.png` — Horizontal bar chart of the top 15 positive and top 15 negative taste drivers (extracted from standardized Ridge coefficients for tabular/genre/language/target-encoded features, plus `TreeExplainer` SHAP summary if LightGBM wins).
5. `outputs/error_audit.csv` — Top 20 largest positive residuals (model loved it, user hated it) and top 20 largest negative residuals (user loved it, model missed it), with `Name, Year, Rating, pred_rating, residual, genres, original_language`.

### 4.7 `src/recommend.py`
**Purpose:** Score unseen films (`watchlist.csv`) and discover + score unseen TV series from TMDB.

**1. Watchlist Scoring (`score_watchlist`):**
- Load `data/tmdb_watchlist.parquet` + `data/embeddings_watchlist.npy`.
- Predict `pred_rating` (clipped `[0.5, 5.0]`) and `p_elite` (`[0, 1]`).
- Compute composite ranking score:
  $$\text{score} = 0.5 \cdot z(\text{pred\_rating}) + 0.5 \cdot z(\text{logit}(p_{\text{elite}}))$$
- Generate a short human-readable `top_drivers` string per row (top 3 positive feature contributions from the linear model or SHAP values, e.g., `"+Thriller, +High TMDB Consensus, +Mind-Bending Embedding"`).
- Export sorted table to `outputs/watchlist_ranked.csv`.

**2. TV Series Discovery & Scoring (`discover_and_score_series`):**
- Fetch candidate TV series from TMDB `/discover/tv` (cached to `data/tmdb_tv_candidates.parquet`) across 3 complementary pools (~800–1,000 unique shows total):
  - **Pool A (Global prestige):** `vote_average.gte=7.4`, `vote_count.gte=250`, pages 1–25, sorted by `vote_count.desc`.
  - **Pool B (Genre-targeted for user's taste):** `with_genres` in Sci-Fi & Fantasy (`10765`), Mystery (`9648`), Crime (`80`), Drama (`18`) with `vote_average.gte=7.2`, `vote_count.gte=150`, pages 1–15.
  - **Pool C (International & Indian prestige):** `original_language` in `["hi", "ko", "ja", "de"]` with `vote_average.gte=7.2`, `vote_count.gte=50`, pages 1–5 each.
- Hydrate details (`/tv/{id}?append_to_response=credits,keywords`) for deduplicated candidates.
- **Strict Exclusion Filter:** Remove any series that matches any title in `watched.csv`, `ratings.csv`, or `watchlist.csv` by EITHER:
  - Exact `tmdb_id` match (for TV titles already enriched in `tmdb_cache.jsonl`), OR
  - Normalized title match (`norm_title` exact match OR `rapidfuzz.fuzz.ratio >= 92` against any watched/rated title or colon-prefix of a watched/rated title—so *Black Mirror*, *Love, Death & Robots*, *Sherlock*, *Chernobyl*, *The Haunting of Hill House*, *Devs*, *Midnight Mass*, *The Penguin*, *BEEF*, *Loki*, *Mare of Easttown*, etc. are guaranteed excluded).
- Also filter out talk shows, news, reality TV, and kids' cartoons (`without_genres=10763,10764,10767,10762`).
- Score all remaining TV candidates with `reg_best.joblib` and `clf_elite_best.joblib`, compute composite score + `top_drivers`, apply a soft diversity view for the Top 25 summary, and write:
  - `outputs/series_recommendations.csv` (full ranked catalog)
  - `outputs/report.md` (concise Markdown report containing CV vs. temporal holdout metrics, top taste drivers, Top 15 Watchlist picks, and Top 20 TV Series recommendations).

### 4.8 `src/cli.py`
Provide a single Typer CLI entrypoint:
- `python -m src.cli ingest`
- `python -m src.cli enrich [--force-refresh]`
- `python -m src.cli features [--force-embeddings]`
- `python -m src.cli train`
- `python -m src.cli diagnostics`
- `python -m src.cli recommend [--top-k 25] [--refresh-tv-pool]`
- `python -m src.cli all` (runs the full pipeline end-to-end, respecting disk caches)

---

## 5. Automated Test Suite (`tests/`)
Implement `pytest` tests verifying correctness before declaring done:
1. `tests/test_ingest.py`: Verifies exact row counts (`1,167` ratings, `1,378` watched, `123` watchlist, `17` likes), Unicode normalization (`Bāhubali`, `Léon`, en-dashes), `is_live_2026` count (`100`), and `is_elite` logic.
2. `tests/test_enrich_matching.py`: Mocked TMDB API tests covering exact movie match, ±1 year mismatch, TV fallback (*Chernobyl*), and colon-split anthology fallback (*Black Mirror: White Christmas*).
3. `tests/test_features_no_leakage.py`: Verifies `SmoothedTargetEncoder` and `PCA` only see training indices inside CV and handle unseen directors/keywords gracefully without NaNs.
4. `tests/test_recommend_dedup.py`: Verifies zero overlap between `series_recommendations.csv` and any title in `watched.csv` / `ratings.csv` (including colon-prefixed anthology series).

---

## 6. Execution Order & Acceptance Gates
Execute in order and verify every gate before moving to the next phase:
1. **Scaffold & Ingest:** Run `pytest tests/test_ingest.py` -> must pass with exact verified counts.
2. **TMDB Enrichment:** Run `python -m src.cli enrich` -> verify match rate **>= 95%** on `ratings.csv` and inspect `outputs/unmatched_titles.csv`.
3. **Feature & Embedding Cache:** Run `python -m src.cli features` -> verify zero NaNs after pipeline transform and cached `.npy` shape `(N_matched, 384)`.
4. **Train & Evaluate:** Run `python -m src.cli train` -> verify best model beats BOTH Dummy baseline (`RMSE ≈ 0.72`) and Public Consensus baseline (`vote_average + year`) on 5-fold CV RMSE and Spearman $\rho$, AND report 2026 temporal holdout metrics in `outputs/model_comparison.json`.
5. **Diagnostics & Recommendations:** Run `python -m src.cli diagnostics && python -m src.cli recommend` -> verify all 4 plots exist in `outputs/plots/`, `outputs/watchlist_ranked.csv` has all matched watchlist rows, `outputs/series_recommendations.csv` passes `tests/test_recommend_dedup.py`, and `outputs/report.md` renders cleanly.
6. **Full Suite Check:** Run `pytest -v` -> 100% pass.
