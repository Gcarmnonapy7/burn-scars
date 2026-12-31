"""Sample points, the labelling page, and scoring against hand labels."""

import base64
import hashlib
import json
from importlib.resources import files
from io import BytesIO
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.features import geometry_mask

from burnscar import burned, indices

LABELS_DIR = Path("labels")
ANSWERS = {"yes", "no", "unsure"}
COLUMNS = 20  # chips per row in the sprite


class LabelError(RuntimeError):
    pass


def points_path(cfg: dict) -> Path:
    return LABELS_DIR / f"{cfg['event_id']}_points.csv"


def labels_path(cfg: dict) -> Path:
    return LABELS_DIR / f"{cfg['event_id']}_labels.csv"


def draw_points(candidate: np.ndarray, allowed: np.ndarray, n: int, seed: int) -> pd.DataFrame:
    """Half the points in the candidate scar, half outside, each half split tuning/test."""
    if n % 4:
        raise LabelError("label.points must be a multiple of 4")
    rng = np.random.default_rng(seed)
    parts = []
    for stratum, where in (("candidate", candidate & allowed), ("outside", ~candidate & allowed)):
        cells = np.flatnonzero(where)
        if len(cells) < n // 2:
            raise LabelError(f"Only {len(cells)} pixels available in stratum {stratum}")
        rows, cols = np.unravel_index(rng.choice(cells, n // 2, replace=False), where.shape)
        parts.append(pd.DataFrame({
            "row": rows, "col": cols, "stratum": stratum,
            "split": ["tuning"] * (n // 4) + ["test"] * (n // 4),
        }))
    # Shuffled before numbering, so an ID says nothing about its stratum or split.
    points = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    points.insert(0, "point_id", [f"p{i:03d}" for i in range(1, n + 1)])
    return points


def points_csv(points: pd.DataFrame) -> str:
    """The sample as text, with the same line endings on every system."""
    return points.to_csv(index=False, lineterminator="\n")


def read_dnbr(cfg: dict):
    path = Path(cfg["data_dir"]) / "silver" / cfg["event_id"] / "dnbr.tif"
    if not path.exists():
        raise LabelError("dnbr.tif is missing. Run `burnscar detect` first.")
    with rasterio.open(path) as d:
        return d.read(1), d.transform, d.crs


def masks(cfg: dict, dnbr: np.ndarray, transform) -> dict[float, np.ndarray]:
    pixel_ha = abs(transform.a * transform.e) / 1e4
    opts = cfg["detect"]
    return {t: burned.burned_mask(dnbr, t, pixel_ha, opts["min_patch_ha"]) for t in opts["thresholds"]}


def make_points(cfg: dict, park: gpd.GeoDataFrame) -> pd.DataFrame:
    dnbr, transform, crs = read_dnbr(cfg)
    in_park = geometry_mask(park.to_crs(crs).geometry, dnbr.shape, transform, invert=True)
    widest = masks(cfg, dnbr, transform)[min(cfg["detect"]["thresholds"])]
    opts = cfg["label"]
    points = draw_points(widest, in_park & ~np.isnan(dnbr), opts["points"], opts["seed"])
    x, y = rasterio.transform.xy(transform, points["row"], points["col"])
    lonlat = gpd.GeoSeries.from_xy(x, y, crs=crs).to_crs(4326)
    points.insert(1, "lon", lonlat.x.round(6).to_numpy())
    points.insert(2, "lat", lonlat.y.round(6).to_numpy())
    return points


def false_colour(scenes: list[dict], role: str) -> np.ndarray:
    """B12, B8A, B04 at 20 m with the same fixed stretch on every date."""
    layers = []
    for band in ("swir22", "nir08", "red"):
        r = next(s for s in scenes if s["role"] == role and s["band"] == band)
        with rasterio.open(r["path"]) as d:
            refl = indices.reflectance(d.read(1), r["scale"], r["offset"], r["nodata"])
        if band == "red":  # 10 m to 20 m by averaging
            h, w = refl.shape
            refl = refl.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
        layers.append(np.clip(np.nan_to_num(refl) / 0.4, 0, 1) * 255)
    return np.dstack(layers).astype("uint8")


def sprite(image: np.ndarray, points: pd.DataFrame, size: int) -> str:
    """One JPEG holding every chip, as a data URI. The point's pixel is at (size/2, size/2)."""
    half = size // 2
    padded = np.pad(image, ((half, half), (half, half), (0, 0)))
    sheet = np.zeros((-(-len(points) // COLUMNS) * size, COLUMNS * size, 3), "uint8")
    for i, (row, col) in enumerate(zip(points["row"], points["col"])):
        y, x = i // COLUMNS * size, i % COLUMNS * size
        sheet[y:y + size, x:x + size] = padded[row:row + size, col:col + size]
    out = BytesIO()
    Image.fromarray(sheet).save(out, "JPEG", quality=92, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


def write_page(cfg: dict, points: pd.DataFrame, scenes: list[dict], dest: Path) -> None:
    """The page gets IDs and pictures only: no index value, stratum, split or location."""
    size = cfg["label"]["chip_px"]
    dates = {s["role"]: s["acquired_at"][:10] for s in scenes}
    data = {
        "sample": hashlib.sha256(points_csv(points).encode()).hexdigest()[:12],
        "ids": points["point_id"].tolist(), "size": size, "columns": COLUMNS,
        "dates": dates,
        "before": sprite(false_colour(scenes, "before"), points, size),
        "after": sprite(false_colour(scenes, "after"), points, size),
    }
    html = files("burnscar").joinpath("label_page.html").read_text()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(html.replace("__DATA__", json.dumps(data)))


def load_labels(cfg: dict) -> pd.DataFrame:
    """Points joined to answers. Every point needs one."""
    if not labels_path(cfg).exists():
        raise LabelError(f"{labels_path(cfg)} is missing. Label the points first.")
    points = pd.read_csv(points_path(cfg))
    answers = pd.read_csv(labels_path(cfg), dtype=str)
    if answers["point_id"].duplicated().any() or set(answers["point_id"]) != set(points["point_id"]):
        raise LabelError("Labels and points do not match one to one.")
    if not set(answers["burned"]) <= ANSWERS:
        raise LabelError(f"Labels must be one of {sorted(ANSWERS)}")
    return points.merge(answers, on="point_id", validate="one_to_one")


def score(truth: np.ndarray, predicted: np.ndarray) -> dict:
    tp = int((truth & predicted).sum())
    fp = int((~truth & predicted).sum())
    fn = int((truth & ~predicted).sum())
    ratio = lambda a, b: a / b if b else None
    return {"iou": ratio(tp, tp + fp + fn), "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn), "n": len(truth)}


def score_thresholds(cfg: dict, labelled: pd.DataFrame, by_threshold: dict, run_id: str) -> tuple[list[dict], float]:
    """Choose on the tuning points; report that one threshold on the test points."""
    usable = labelled[labelled["burned"] != "unsure"]

    def rate(split: str, t: float) -> dict:
        p = usable[usable["split"] == split]
        got = score((p["burned"] == "yes").to_numpy(), by_threshold[t][p["row"], p["col"]])
        return {"event_id": cfg["event_id"], "method": burned.METHOD, "threshold": t,
                "test_set": f"brasilia_{split}", **got, "run_id": run_id}

    if cfg["label"]["tie_break"] != "highest":
        raise LabelError("Only tie_break: highest is implemented")
    tuning = [rate("tuning", t) for t in by_threshold]
    if any(r["f1"] is None for r in tuning):
        raise LabelError("F1 is undefined: no burned points in the tuning set")
    chosen = max(tuning, key=lambda r: (r["f1"], r["threshold"]))["threshold"]
    return [*tuning, rate("test", chosen)], chosen
