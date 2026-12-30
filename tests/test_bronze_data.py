"""Phase 1 acceptance checks on the real files. Run `burnscar ingest` first."""

from pathlib import Path

import geopandas as gpd
import pyarrow.parquet as pq
import pytest
import rasterio
from rasterio.features import geometry_mask

from burnscar.config import load
from burnscar.ingest import sha256

pytestmark = pytest.mark.data
CFG = load(Path("configs/pnb_2024.yaml"))
BRONZE = Path(CFG["data_dir"]) / "bronze"


@pytest.fixture(scope="module")
def rows():
    return pq.read_table(BRONZE / "bronze_scenes.parquet").to_pylist()


def test_every_scene_and_band_is_present_and_intact(rows):
    assert {(r["scene_id"], r["band"]) for r in rows} == {
        (s, b) for s in CFG["scenes"].values() for b in CFG["bands"]
    }
    assert all(sha256(r["path"]) == r["sha256"] for r in rows)


def test_reflectance_bands_have_scale_and_offset(rows):
    assert all(r["scale"] is not None and r["offset"] is not None for r in rows if r["band"] != "scl")


def test_both_dates_share_the_same_grid(rows):
    for band in CFG["bands"]:
        grids = set()
        for r in rows:
            if r["band"] == band:
                with rasterio.open(r["path"]) as d:
                    grids.add((d.crs.to_epsg(), d.transform, d.shape))
        assert len(grids) == 1, band


def test_park_is_fully_covered_by_valid_pixels(rows):
    park = gpd.read_parquet(BRONZE / "bronze_boundary.parquet")
    assert len(park) == 1 and park.geometry.is_valid.all()
    for r in rows:
        with rasterio.open(r["path"]) as d:
            shape = park.to_crs(d.crs).geometry.iloc[0]
            left, bottom, right, top = shape.bounds
            b = d.bounds
            assert b.left <= left and b.bottom <= bottom and b.right >= right and b.top >= top
            inside = geometry_mask([shape], d.shape, d.transform, invert=True, all_touched=True)
            assert (d.read(1)[inside] != d.nodata).all(), r["path"]


def test_boundary_area_matches_the_official_attribute():
    park = gpd.read_parquet(BRONZE / "bronze_boundary.parquet").iloc[0]
    geod = gpd.GeoSeries([park.geometry], crs=4674).crs.get_geod()
    area_ha = abs(geod.geometry_area_perimeter(park.geometry)[0]) / 1e4
    assert area_ha == pytest.approx(float(park["ha_total"]), rel=0.01)
