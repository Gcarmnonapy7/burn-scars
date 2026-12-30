"""Offline tests for the index, the mask and the area."""

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from burnscar import burned, indices

TRANSFORM = from_origin(810000, 8270000, 20, 20)
UTM = 32722


def test_offset_is_applied():
    got = indices.reflectance(np.array([3000, 500, 0], "uint16"), 0.0001, -0.1, 0)
    assert got[0] == pytest.approx(0.2)
    assert got[1] == 0          # below zero after the offset
    assert np.isnan(got[2])     # no-data


def test_known_nbr_value():
    got = indices.nbr(np.array([0.3, 0.1, 0.0]), np.array([0.1, 0.3, 0.0]))
    assert got[:2] == pytest.approx([0.5, -0.5])
    assert np.isnan(got[2])


def test_burning_gives_positive_dnbr():
    assert indices.dnbr(np.array([0.5]), np.array([-0.5]))[0] == 1


def test_synthetic_square_area_is_split_by_the_park():
    dnbr = np.zeros((200, 200))
    dnbr[50:100, 50:100] = 0.5                       # 50 x 50 pixels of 20 m = 100 ha
    mask = burned.burned_mask(dnbr, 0.2, 0.04, 1)
    patches = burned.to_patches(mask, TRANSFORM, UTM)
    park = gpd.GeoDataFrame(geometry=[box(811000, 8260000, 811500, 8280000)], crs=UTM)  # west half
    parts = burned.split_by_park(patches, park, 6933)
    area = parts.set_index("inside_park")["area_ha"]
    # The scene is near the edge of its UTM zone, so true area differs from 100 ha by about 0.1%.
    assert area.sum() == pytest.approx(100, rel=0.005)
    assert area[True] == pytest.approx(area[False], rel=1e-3)
    geod = patches.crs.get_geod()
    true_ha = abs(geod.geometry_area_perimeter(patches.to_crs(4326).geometry.iloc[0])[0]) / 1e4
    assert area.sum() == pytest.approx(true_ha, rel=1e-4)


def test_small_patches_and_masked_pixels_are_dropped():
    dnbr = np.zeros((40, 40))
    dnbr[0:4, 0:6] = 0.5                             # 24 pixels, under 1 ha
    dnbr[10:15, 10:15] = 0.5                         # 25 pixels, exactly 1 ha
    dnbr[30, 30] = np.nan
    mask = burned.burned_mask(dnbr, 0.2, 0.04, 1)
    assert mask.sum() == 25 and mask[12, 12]


def test_dark_and_unclassified_pixels_are_kept(tmp_path):
    rows = []
    scl = np.array([[2, 7, 3, 9]], "uint8")          # dark, unclassified, cloud shadow, cloud
    values = {"before": (4000, 2000), "after": (2000, 4000)}
    for role, (nir, swir) in values.items():
        for band, data in {
            "nir08": np.full((1, 4), nir, "uint16"),
            "swir22": np.full((1, 4), swir, "uint16"),
            "scl": scl if role == "after" else np.full((1, 4), 5, "uint8"),
        }.items():
            path = tmp_path / f"{role}_{band}.tif"
            with rasterio.open(path, "w", driver="GTiff", dtype=data.dtype, count=1, width=4,
                               height=1, crs=UTM, transform=TRANSFORM, nodata=0) as d:
                d.write(data, 1)
            rows.append({"role": role, "band": band, "path": path, "scale": 0.0001,
                         "offset": -0.1, "nodata": 0})
    got, _ = burned.load_dnbr(rows, [0, 1, 3, 6, 8, 9, 10])
    assert got[0, :2] == pytest.approx([1.0, 1.0])   # NBR goes from 0.5 to -0.5
    assert np.isnan(got[0, 2:]).all()
