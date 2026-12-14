"""Typer CLI entrypoint for the Letterboxd ML pipeline."""

from __future__ import annotations

import typer
from rich.console import Console

from src.config import get_settings

app = typer.Typer(help="Personalized Letterboxd Taste Model & Movie/Series Recommender")
console = Console()


@app.command()
def ingest() -> None:
    """Ingest and normalize Letterboxd CSVs."""
    from src.ingest import run_ingest

    cfg = get_settings()
    r, w, wl = run_ingest(cfg)
    console.print(f"[green]Ingest complete:[/green] ratings={len(r)}, watched={len(w)}, watchlist={len(wl)}")


@app.command()
def enrich(force_refresh: bool = typer.Option(False, "--force-refresh")) -> None:
    """Enrich ratings and watchlist via TMDB API."""
    from src.enrich_tmdb import run_enrich

    cfg = get_settings()
    r, wl = run_enrich(cfg, force_refresh=force_refresh)
    console.print(f"[green]Enrich complete:[/green] ratings_matched={len(r)}, watchlist_matched={len(wl)}")


@app.command(name="enrich-external")
def enrich_external(
    include_candidates: bool = typer.Option(True, "--include-candidates/--no-candidates"),
    max_omdb: int = typer.Option(900, "--max-omdb"),
    force_imdb: bool = typer.Option(False, "--force-imdb"),
) -> None:
    """Backfill TMDB craft/IMDb IDs and enrich with IMDb, Wikipedia reception, and OMDb."""
    from src.enrich_external import run_enrich_external
    from src.enrich_tmdb import backfill_candidate_parquets

    cfg = get_settings()
    if include_candidates:
        bf = backfill_candidate_parquets(cfg)
        console.print(f"[cyan]Candidate backfill:[/cyan] {bf}")
    summary = run_enrich_external(
        cfg,
        include_candidates=include_candidates,
        max_omdb_requests=max_omdb,
        force_imdb=force_imdb,
    )
    console.print(f"[green]External enrichment complete:[/green] {summary}")


@app.command(name="build-cf")
def build_cf(
    min_ratings: int = typer.Option(10, "--min-ratings"),
    force: bool = typer.Option(False, "--force"),
) -> None:
    """Build MovieLens 32M collaborative filtering item factors."""
    from src.cf_movielens import build_movielens_factors

    cfg = get_settings()
    info = build_movielens_factors(cfg, min_movie_ratings=min_ratings, force=force)
    console.print(f"[green]MovieLens CF ready:[/green] {info}")


@app.command()
def features(force_embeddings: bool = typer.Option(False, "--force-embeddings")) -> None:
    """Compute and cache dense text embeddings and validate feature pipeline."""
    from src.features import run_features

    cfg = get_settings()
    info = run_features(cfg, force_embeddings=force_embeddings)
    console.print(f"[green]Features complete:[/green] {info}")


@app.command()
def train(mode: str = typer.Option("standard", "--mode")) -> None:
    """Train and benchmark regression & classification models."""
    from src.train import run_train

    cfg = get_settings()
    comp = run_train(cfg, mode=mode)
    console.print(
        f"[green]Training complete ({mode}):[/green] reg={comp['winner_regressor']}, clf={comp['winner_classifier']}"
    )


@app.command()
def diagnostics(mode: str = typer.Option("standard", "--mode")) -> None:
    """Generate diagnostic plots and error audit CSV."""
    from src.diagnostics import run_diagnostics

    cfg = get_settings()
    run_diagnostics(cfg, mode=mode)
    console.print(f"[green]Diagnostics ({mode}) saved to[/green] {cfg.plots_dir}")


@app.command()
def recommend(
    refresh_pool: bool = typer.Option(False, "--refresh-pool"),
    mode: str = typer.Option("standard", "--mode"),
) -> None:
    """Score watchlist and discover unseen movies + TV series."""
    from src.recommend import run_recommend

    cfg = get_settings()
    res = run_recommend(cfg, refresh_pool=refresh_pool, mode=mode)
    console.print(
        f"[green]Recommendations complete ({mode}):[/green] "
        f"watchlist={len(res['watchlist'])}, movies={len(res['movies'])}, series={len(res['series'])}"
    )


@app.command()
def all(
    force_refresh: bool = typer.Option(False, "--force-refresh"),
    force_embeddings: bool = typer.Option(False, "--force-embeddings"),
    refresh_pool: bool = typer.Option(False, "--refresh-pool"),
) -> None:
    """Run the entire pipeline end-to-end."""
    ingest()
    enrich(force_refresh=force_refresh)
    enrich_external()
    features(force_embeddings=force_embeddings)
    train()
    diagnostics()
    recommend(refresh_pool=refresh_pool)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
) -> None:
    """Launch the interactive web dashboard."""
    import uvicorn

    console.print(f"[green]Starting web dashboard at[/green] http://{host}:{port}")
    uvicorn.run("src.web:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
