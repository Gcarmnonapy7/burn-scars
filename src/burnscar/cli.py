"""Command line entry points. Later phases add their commands here."""

from pathlib import Path
from typing import Annotated

import geopandas as gpd
import pyarrow.parquet as pq
import typer

from burnscar import burned, config, lakehouse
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
    run = config.new_run(cfg, "ingest")
    table = Path(cfg["data_dir"]) / "bronze" / "bronze_scenes.parquet"
    try:
        rows, scene_files = ingest_scenes(cfg)
        lakehouse.write(rows, lakehouse.BRONZE_SCENES, table)
        _, boundary_files = ingest_boundary(cfg)
    except IngestError as e:
        typer.echo(f"Ingest failed: {e}", err=True)
        raise typer.Exit(1)
    downloads = scene_files + boundary_files
    config.save_run(cfg, run, downloads=downloads)
    for role, scene, bands in lakehouse.query(
        "select role, scene_id, count(*) from t group by all order by max(acquired_at)", table
    ):
        typer.echo(f"{role:7} {scene}  {bands} bands")
    typer.echo(f"Files downloaded: {downloads}. Run {run['run_id']}")


@app.command()
def detect(config_path: Config) -> None:
    """Measure the burned area with dNBR at every threshold in the config."""
    cfg = config.load(config_path)
    data = Path(cfg["data_dir"])
    scenes_table = data / "bronze" / "bronze_scenes.parquet"
    boundary = data / "bronze" / "bronze_boundary.parquet"
    if not (scenes_table.exists() and boundary.exists()):
        typer.echo("Bronze files are missing. Run `burnscar ingest` first.", err=True)
        raise typer.Exit(1)
    run = config.new_run(cfg, "detect")
    polygons, summary = burned.detect(
        cfg, pq.read_table(scenes_table).to_pylist(), gpd.read_parquet(boundary), run["run_id"]
    )
    polygons.to_parquet(data / "silver" / "silver_burn_polygons.parquet")
    gold = data / "gold" / "gold_burn_summary.parquet"
    lakehouse.write(summary, lakehouse.GOLD_BURN_SUMMARY, gold)
    config.save_run(cfg, run)
    typer.echo("threshold  ha inside park  ha outside (window only)")
    for t, inside, outside in lakehouse.query(
        "select threshold, ha_inside, ha_outside from t order by threshold", gold
    ):
        typer.echo(f"{t:9.2f}  {inside:14,.1f}  {outside:24,.1f}")
    typer.echo(f"No threshold is chosen yet; that needs labels (phase 3). Run {run['run_id']}")
