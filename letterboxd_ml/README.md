# Letterboxd Taste Model & Movie/TV Recommender

End-to-end personalized ML pipeline that trains a film rating regressor and calibrated "elite pick" (`4.5★+` or liked) classifier on a Letterboxd export, validates via 5-fold stratified CV and 2026 temporal holdout, and scores:
1. Unwatched films in `watchlist.csv`
2. Unseen movies discovered via TMDB `/discover/movie`
3. Unseen TV series discovered via TMDB `/discover/tv`

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# Add your TMDB_API_KEY and LETTERBOXD_DIR in .env
```

## CLI Usage

```bash
python -m src.cli ingest
python -m src.cli enrich
python -m src.cli features
python -m src.cli train
python -m src.cli diagnostics
python -m src.cli recommend
# Or run all steps end-to-end:
python -m src.cli all
```

## Tests

```bash
pytest -v
```
