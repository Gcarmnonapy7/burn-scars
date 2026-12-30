"""Silver layer: dNBR, burned patches and their area, split by the park boundary."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask, shapes
from scipy import ndimage
from shapely.geometry import shape

from burnscar import indices

METHOD = "dnbr"
EIGHT_NEIGHBOURS = np.ones((3, 3))


def load_dnbr(scenes: list[dict], mask_scl: list[int]) -> tuple[np.ndarray, dict]:
    """dNBR on the 20 m grid, NaN where either date is masked, and the raster profile."""
    by_key = {(r["role"], r["band"]): r for r in scenes}

    def read(role: str, band: str) -> tuple[np.ndarray, dict]:
        with rasterio.open(by_key[role, band]["path"]) as d:
            return d.read(1), d.profile

    nbrs = {}
    for role in ("before", "after"):
        bands = {}
        for band in ("nir08", "swir22"):
            row = by_key[role, band]
            values, profile = read(role, band)
            bands[band] = indices.reflectance(values, row["scale"], row["offset"], row["nodata"])
        value = indices.nbr(bands["nir08"], bands["swir22"])
        value[np.isin(read(role, "scl")[0], mask_scl)] = np.nan
        nbrs[role] = value
    return indices.dnbr(nbrs["before"], nbrs["after"]), profile


def burned_mask(dnbr: np.ndarray, threshold: float, pixel_ha: float, min_ha: float) -> np.ndarray:
    """Pixels above the threshold, without patches smaller than min_ha."""
    labels, _ = ndimage.label(dnbr > threshold, structure=EIGHT_NEIGHBOURS)
    big_enough = np.bincount(labels.ravel()) * pixel_ha >= min_ha - 1e-9
    big_enough[0] = False
    return big_enough[labels]


def to_patches(mask: np.ndarray, transform, crs) -> gpd.GeoDataFrame:
    """One polygon per connected patch."""
    found = shapes(mask.astype("uint8"), mask=mask, transform=transform, connectivity=8)
    geoms = [shape(g).buffer(0) for g, _ in found]
    return gpd.GeoDataFrame({"patch_id": range(len(geoms))}, geometry=geoms, crs=crs)


def split_by_park(patches: gpd.GeoDataFrame, park: gpd.GeoDataFrame, epsg: int) -> gpd.GeoDataFrame:
    """Cut patches at the boundary and measure each part in an equal-area projection."""
    outline = park.to_crs(patches.crs).geometry.union_all()
    parts = []
    for inside in (True, False):
        cut = patches.geometry.intersection(outline) if inside else patches.geometry.difference(outline)
        parts.append(patches.assign(inside_park=inside).set_geometry(cut))
    out = pd.concat(parts, ignore_index=True)
    out["area_ha"] = out.geometry.to_crs(epsg).area / 1e4
    return out[out["area_ha"] > 0].reset_index(drop=True)


def detect(cfg: dict, scenes: list[dict], park: gpd.GeoDataFrame, run_id: str) -> tuple[gpd.GeoDataFrame, list[dict]]:
    """Return silver polygons and gold summary rows for every threshold."""
    opts = cfg["detect"]
    dnbr, profile = load_dnbr(scenes, opts["mask_scl"])
    transform, crs = profile["transform"], profile["crs"]
    pixel_ha = abs(transform.a * transform.e) / 1e4

    raster = Path(cfg["data_dir"]) / "silver" / cfg["event_id"] / "dnbr.tif"
    raster.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(raster, "w", **{**profile, "dtype": "float32", "nodata": np.nan}) as out:
        out.write(dnbr.astype("float32"), 1)

    in_park = geometry_mask(park.to_crs(crs).geometry, dnbr.shape, transform, invert=True)
    unmeasured = float((np.isnan(dnbr) & in_park).sum() * pixel_ha)

    polygons, summary = [], []
    for t in opts["thresholds"]:
        mask = burned_mask(dnbr, t, pixel_ha, opts["min_patch_ha"])
        patches = split_by_park(to_patches(mask, transform, crs), park, opts["equal_area_epsg"])
        patches.insert(0, "event_id", cfg["event_id"])
        patches.insert(1, "method", METHOD)
        patches.insert(2, "threshold", t)
        patches["run_id"] = run_id
        polygons.append(patches)
        area = patches.groupby("inside_park")["area_ha"].sum()
        summary.append({
            "event_id": cfg["event_id"], "method": METHOD, "threshold": t,
            "ha_inside": float(area.get(True, 0)), "ha_outside": float(area.get(False, 0)),
            "ha_unmeasured_inside": unmeasured,
            # Loaded in phase 3, only after the threshold has been chosen from labels.
            "ha_official": None, "diff_pct": None, "run_id": run_id,
        })
    return pd.concat(polygons, ignore_index=True), summary
