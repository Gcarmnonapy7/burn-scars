"""Command line entry points. Later phases add their commands here."""

from pathlib import Path
from typing import Annotated

import geopandas as gpd
import pyarrow.parquet as pq
import typer

from burnscar import burned, config, labels, lakehouse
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


@app.command()
def label(config_path: Config) -> None:
    """Draw the points to classify and write the labelling page."""
    cfg = config.load(config_path)
    bronze = Path(cfg["data_dir"]) / "bronze"
    path = labels.points_path(cfg)
    try:
        points = labels.make_points(cfg, gpd.read_parquet(bronze / "bronze_boundary.parquet"))
        if path.exists() and path.read_text() != labels.points_csv(points):
            raise labels.LabelError(f"{path} holds a different sample. Existing labels would no longer fit.")
    except labels.LabelError as e:
        typer.echo(f"Label failed: {e}", err=True)
        raise typer.Exit(1)
    path.parent.mkdir(exist_ok=True)
    path.write_text(labels.points_csv(points), newline="\n")
    page = Path("out") / "label.html"
    labels.write_page(cfg, points, pq.read_table(bronze / "bronze_scenes.parquet").to_pylist(), page)
    typer.echo(f"{len(points)} points in {path}. Open {page} and save the answers as {labels.labels_path(cfg)}")


@app.command()
def score(config_path: Config) -> None:
    """Choose the threshold from hand labels, then compare with the official figure."""
    cfg = config.load(config_path)
    data = Path(cfg["data_dir"])
    run = config.new_run(cfg, "score")
    try:
        labelled = labels.load_labels(cfg)
        dnbr, transform, _ = labels.read_dnbr(cfg)
        scores, chosen = labels.score_thresholds(
            cfg, labelled, labels.masks(cfg, dnbr, transform), run["run_id"]
        )
    except labels.LabelError as e:
        typer.echo(f"Score failed: {e}", err=True)
        raise typer.Exit(1)
    labelled.to_parquet(data / "silver" / "silver_label_points.parquet")
    scores_table = data / "gold" / "gold_method_scores.parquet"
    lakehouse.write(scores, lakehouse.GOLD_METHOD_SCORES, scores_table)

    # The choice is on disk. Only now is the official figure read.
    official = cfg["official"]["ha"]
    summary_table = data / "gold" / "gold_burn_summary.parquet"
    summary = pq.read_table(summary_table).to_pylist()
    for r in summary:
        r["ha_official"] = official
        r["diff_pct"] = (r["ha_inside"] - official) / official * 100
    lakehouse.write(summary, lakehouse.GOLD_BURN_SUMMARY, summary_table)
    config.save_run(cfg, run, chosen_threshold=chosen)

    typer.echo("points            threshold     F1    IoU  precision  recall    n")
    for r in scores:
        cells = "  ".join("  n/a" if r[k] is None else f"{r[k]:5.3f}" for k in ("f1", "iou", "precision", "recall"))
        typer.echo(f"{r['test_set']:17} {r['threshold']:8.2f}  {cells}  {r['n']:4d}")
    row = next(r for r in summary if r["threshold"] == chosen)
    typer.echo(f"Chosen threshold {chosen}: {row['ha_inside']:,.0f} ha inside the park, "
               f"{row['diff_pct']:+.1f}% against {official:,} ha")
