"""Bronze layer: STAC items, windowed band reads and the park boundary.

Values are stored exactly as published. Scale and offset are recorded, never applied.
"""

import hashlib
import json
import math
import re
import time
from pathlib import Path

import pyarrow.parquet as pq
import rasterio
import requests
from pyproj import Transformer
from pystac_client import Client
from pystac_client.exceptions import APIError
from rasterio.windows import from_bounds

TIMEOUT = 60
GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MAX_RETRY": 4,
    "GDAL_HTTP_RETRY_DELAY": 2,
}


class IngestError(RuntimeError):
    pass


def download(url: str, attempts: int = 4) -> requests.Response:
    """GET with retries. A 4xx answer is final, except 408 and 429."""
    for attempt in range(1, attempts + 1):
        try:
            r = requests.get(url, timeout=TIMEOUT)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            status = getattr(e.response, "status_code", None)
            final = status is not None and 400 <= status < 500 and status not in (408, 429)
            if final or attempt == attempts:
                raise
            time.sleep(2**attempt)


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def snapped_bounds(bbox, epsg: int, buffer_m: float, snap_m: float) -> tuple:
    """Project a lon/lat box, add a margin and round outwards to the shared grid."""
    west, south, east, north = Transformer.from_crs(4326, epsg, always_xy=True).transform_bounds(
        *bbox, densify_pts=21
    )
    down = lambda v: math.floor((v - buffer_m) / snap_m) * snap_m
    up = lambda v: math.ceil((v + buffer_m) / snap_m) * snap_m
    return down(west), down(south), up(east), up(north)


def static_item_url(base: str, scene_id: str) -> str:
    m = re.fullmatch(r"S2[A-D]_T(\d{2})([A-Z])([A-Z]{2})_(\d{4})(\d{2})\d{2}T\d{6}_L2A", scene_id)
    if not m:
        raise IngestError(f"Unexpected scene ID: {scene_id}")
    zone, lat, square, year, month = m.groups()
    return f"{base}/{int(zone)}/{lat}/{square}/{year}/{int(month)}/{scene_id}/{scene_id}.json"


def fetch_item(stac: dict, scene_id: str) -> tuple[dict, str]:
    """Return the STAC item and where it came from."""
    try:
        client = Client.open(stac["api"], timeout=TIMEOUT)
        found = list(client.search(collections=[stac["collection"]], ids=[scene_id]).items())
    except (APIError, requests.RequestException) as api_error:
        url = static_item_url(stac["static_items"], scene_id)
        try:
            r = download(url)
        except requests.RequestException as e:
            raise IngestError(f"{scene_id}: API failed ({api_error}); static item failed ({e})")
        item, source = r.json(), url
    else:
        if len(found) != 1:
            raise IngestError(f"{scene_id}: expected 1 item from the API, got {len(found)}")
        item, source = found[0].to_dict(), stac["api"]
    if item["id"] != scene_id:
        raise IngestError(f"Asked for {scene_id}, got {item['id']}")
    return item, source


def item_epsg(item: dict) -> int:
    p = item["properties"]
    return int(p["proj:epsg"] if p.get("proj:epsg") else p["proj:code"].split(":")[1])


def read_window(href: str, bounds: tuple, dest: Path) -> None:
    """Copy one window of a remote band to a local GeoTIFF, values unchanged."""
    with rasterio.Env(**GDAL_ENV), rasterio.open(href) as src:
        b = src.bounds
        if bounds[0] < b.left or bounds[1] < b.bottom or bounds[2] > b.right or bounds[3] > b.top:
            raise IngestError(f"Window {bounds} is not inside {href}")
        window = from_bounds(*bounds, src.transform).round_offsets().round_lengths()
        profile = {
            "driver": "GTiff", "dtype": src.dtypes[0], "count": 1, "crs": src.crs,
            "width": window.width, "height": window.height, "nodata": src.nodata,
            "transform": src.window_transform(window), "compress": "deflate", "tiled": True,
        }
        data = src.read(1, window=window)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with rasterio.open(tmp, "w", **profile) as out:
        out.write(data, 1)
    tmp.replace(dest)


def previous_rows(table: Path) -> dict:
    if not table.exists():
        return {}
    return {(r["scene_id"], r["band"]): r for r in pq.read_table(table).to_pylist()}


def is_current(row: dict | None, bounds: tuple) -> bool:
    """A stored band is reused only if its window and its checksum still match."""
    if row is None or tuple(row["bounds"]) != tuple(map(float, bounds)):
        return False
    path = Path(row["path"])
    return path.exists() and sha256(path) == row["sha256"]


def ingest_scenes(cfg: dict) -> tuple[list[dict], int]:
    """Return one row per scene and band, and how many files were downloaded."""
    bronze = Path(cfg["data_dir"]) / "bronze"
    old = previous_rows(bronze / "bronze_scenes.parquet")
    rows, downloads = [], 0
    for role, scene_id in cfg["scenes"].items():
        folder = bronze / cfg["event_id"] / scene_id
        item_path = folder / "item.json"
        if item_path.exists():
            item = json.loads(item_path.read_text())
        else:
            item, source = fetch_item(cfg["stac"], scene_id)
            item["burnscar:source"] = source
            folder.mkdir(parents=True, exist_ok=True)
            item_path.write_text(json.dumps(item, indent=1))
            downloads += 1
        w = cfg["window"]
        bounds = snapped_bounds(w["bbox"], item_epsg(item), w["buffer_m"], w["snap_m"])
        for band in cfg["bands"]:
            row = old.get((scene_id, band))
            if not is_current(row, bounds):
                asset = item["assets"][band]
                meta = asset["raster:bands"][0]
                path = folder / f"{band}.tif"
                read_window(asset["href"], bounds, path)
                downloads += 1
                row = {
                    "event_id": cfg["event_id"], "role": role, "scene_id": scene_id, "band": band,
                    "acquired_at": item["properties"]["datetime"],
                    # SCL is a class map, so it has no scale or offset.
                    "scale": meta.get("scale"), "offset": meta.get("offset"),
                    "nodata": meta.get("nodata"), "bounds": [float(v) for v in bounds],
                    "href": asset["href"], "item_source": item["burnscar:source"],
                    "sha256": sha256(path), "path": str(path),
                }
            rows.append(row)
    return rows, downloads
