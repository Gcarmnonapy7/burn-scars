"""Command line entry points. Later phases add their commands here."""

from pathlib import Path
from typing import Annotated

import typer

from burnscar import config, lakehouse
from burnscar.boundary import ingest_boundary
from burnscar.ingest import IngestError, ingest_scenes

app = typer.Typer(no_args_is_help=True, add_completion=False)
Config = Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)]


@app.callback()
def main() -> None:
    """Measure burned area from free Sentinel-2 images."""


@app.command()
def ingest(config_path: Config) -> None:
    """Fetch the band windows and the park boundary into the bronze layer."""
    cfg = config.load(config_path)
    table = Path(cfg["data_dir"]) / "bronze" / "bronze_scenes.parquet"
    try:
        rows, scene_files = ingest_scenes(cfg)
        lakehouse.write(rows, lakehouse.BRONZE_SCENES, table)
        _, boundary_files = ingest_boundary(cfg)
    except IngestError as e:
        typer.echo(f"Ingest failed: {e}", err=True)
        raise typer.Exit(1)
    downloads = scene_files + boundary_files
    run = config.record_run(cfg, "ingest", downloads=downloads)
    for role, scene, bands in lakehouse.query(
        "select role, scene_id, count(*) from t group by all order by max(acquired_at)", table
    ):
        typer.echo(f"{role:7} {scene}  {bands} bands")
    typer.echo(f"Files downloaded: {downloads}. Run {run['run_id']}")
