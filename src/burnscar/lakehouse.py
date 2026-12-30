"""Parquet writes and DuckDB reads."""

from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

BRONZE_SCENES = pa.schema([
    ("event_id", pa.string()), ("role", pa.string()), ("scene_id", pa.string()),
    ("band", pa.string()), ("acquired_at", pa.string()), ("scale", pa.float64()),
    ("offset", pa.float64()), ("nodata", pa.float64()), ("bounds", pa.list_(pa.float64())),
    ("href", pa.string()), ("item_source", pa.string()), ("sha256", pa.string()),
    ("path", pa.string()),
])

GOLD_BURN_SUMMARY = pa.schema([
    ("event_id", pa.string()), ("method", pa.string()), ("threshold", pa.float64()),
    ("ha_inside", pa.float64()), ("ha_outside", pa.float64()),
    ("ha_unmeasured_inside", pa.float64()), ("ha_official", pa.float64()),
    ("diff_pct", pa.float64()), ("run_id", pa.string()),
])

GOLD_METHOD_SCORES = pa.schema([
    ("event_id", pa.string()), ("method", pa.string()), ("threshold", pa.float64()),
    ("test_set", pa.string()), ("iou", pa.float64()), ("precision", pa.float64()),
    ("recall", pa.float64()), ("f1", pa.float64()), ("n", pa.int64()), ("run_id", pa.string()),
])


def write(rows: list[dict], schema: pa.Schema, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), tmp)
    tmp.replace(path)


def query(sql: str, path: Path) -> list[tuple]:
    """Run SQL against one Parquet file, exposed as the view `t`."""
    with duckdb.connect() as con:
        con.from_parquet(str(path)).create_view("t")
        return con.sql(sql).fetchall()
