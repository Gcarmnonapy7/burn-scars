"""Phase 2 acceptance checks on the real files. Run ingest and detect first."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pyarrow.parquet as pq
import pytest
import rasterio
from rasterio.features import geometry_mask

from burnscar import indices
from burnscar.config import load

pytestmark = pytest.mark.data
CFG = load(Path("configs/pnb_2024.yaml"))
DATA = Path(CFG["data_dir"])
NATIONAL_FOREST = "0000.00.0086"


@pytest.fixture(scope="module")
def polygons():
    return gpd.read_parquet(DATA / "silver" / "silver_burn_polygons.parquet")


@pytest.fixture(scope="module")
def summary():
    return pq.read_table(DATA / "gold" / "gold_burn_summary.parquet").to_pylist()


def test_summary_covers_every_threshold_and_matches_the_polygons(polygons, summary):
    assert [r["threshold"] for r in summary] == CFG["detect"]["thresholds"]
    for r in summary:
        p = polygons[polygons["threshold"] == r["threshold"]]
        assert r["ha_inside"] == pytest.approx(p.loc[p["inside_park"], "area_ha"].sum())
        assert r["ha_outside"] == pytest.approx(p.loc[~p["inside_park"], "area_ha"].sum())


def test_official_figure_appears_only_after_scoring(summary):
    if not (DATA / "gold" / "gold_method_scores.parquet").exists():
        assert all(r["ha_official"] is None and r["diff_pct"] is None for r in summary)


def test_old_national_forest_scar_is_not_new_burn(polygons):
    archive = DATA / "bronze" / "icmbio" / CFG["boundary"]["url"].rsplit("/", 1)[1]
    units = gpd.read_file(f"zip://{archive.resolve()}")
    forest = units[units["cd_cnuc"] == NATIONAL_FOREST].to_crs(polygons.crs)
    assert len(forest) == 1

    # The old scar has to be there on the before date, or this check proves nothing.
    rows = pq.read_table(DATA / "bronze" / "bronze_scenes.parquet").to_pylist()
    refl = {}
    for r in rows:
        if r["role"] == "before" and r["band"] in ("nir08", "swir22"):
            with rasterio.open(r["path"]) as d:
                refl[r["band"]] = indices.reflectance(d.read(1), r["scale"], r["offset"], r["nodata"])
                inside = geometry_mask(forest.geometry, d.shape, d.transform, invert=True)
    dark_ha = np.sum((indices.nbr(refl["nir08"], refl["swir22"]) < -0.1) & inside) * 0.04
    assert dark_ha > 1000

    outline = forest.geometry.union_all()
    for t in CFG["detect"]["thresholds"]:
        new = polygons[polygons["threshold"] == t].geometry.intersection(outline)
        assert new.to_crs(CFG["detect"]["equal_area_epsg"]).area.sum() / 1e4 < 1, t
