"""Offline tests for the ingest logic."""

import numpy as np
import pytest
import rasterio
import requests
from rasterio.transform import from_origin

from burnscar import ingest
from burnscar.config import load

SCENE = "S2B_T22LHH_20240913T133156_L2A"


def test_bounds_snap_outwards_to_the_shared_grid():
    raw = ingest.snapped_bounds((-48.165, -15.783, -47.86, -15.483), 32722, 0, 1)
    got = ingest.snapped_bounds((-48.165, -15.783, -47.86, -15.483), 32722, 2000, 20)
    assert all(v % 20 == 0 for v in got)
    assert 2000 <= raw[0] - got[0] + 1 and raw[0] - got[0] < 2020
    assert 2000 <= got[3] - raw[3] + 1 and got[3] - raw[3] < 2020


def test_static_item_url():
    assert ingest.static_item_url("https://x", SCENE) == f"https://x/22/L/HH/2024/9/{SCENE}/{SCENE}.json"
    with pytest.raises(ingest.IngestError):
        ingest.static_item_url("https://x", "../../etc")


@pytest.fixture
def band(tmp_path):
    path = tmp_path / "src.tif"
    data = np.arange(100, dtype="uint16").reshape(10, 10)
    with rasterio.open(path, "w", driver="GTiff", dtype="uint16", count=1, width=10, height=10,
                       crs=32722, transform=from_origin(0, 200, 20, 20), nodata=0) as d:
        d.write(data, 1)
    return path, data


def test_read_window_keeps_raw_values_and_position(band, tmp_path):
    src, data = band
    dest = tmp_path / "out" / "w.tif"
    ingest.read_window(str(src), (40, 100, 100, 160), dest)
    with rasterio.open(dest) as d:
        assert tuple(d.bounds) == (40, 100, 100, 160)
        assert d.nodata == 0
        np.testing.assert_array_equal(d.read(1), data[2:5, 2:5])


def test_window_outside_the_scene_is_refused(band, tmp_path):
    with pytest.raises(ingest.IngestError, match="not inside"):
        ingest.read_window(str(band[0]), (-20, 100, 100, 160), tmp_path / "w.tif")


def test_changed_file_or_window_is_not_reused(band):
    path, _ = band
    row = {"bounds": [0.0, 1.0, 2.0, 3.0], "path": str(path), "sha256": ingest.sha256(path)}
    assert ingest.is_current(row, (0, 1, 2, 3))
    assert not ingest.is_current(row, (0, 1, 2, 4))
    path.write_bytes(b"damaged")
    assert not ingest.is_current(row, (0, 1, 2, 3))


def test_static_item_used_when_api_is_down(monkeypatch):
    def down(*a, **k):
        raise requests.ConnectionError("down")

    class Reply:
        raise_for_status = staticmethod(lambda: None)
        json = staticmethod(lambda: {"id": SCENE})

    monkeypatch.setattr(ingest.Client, "open", down)
    monkeypatch.setattr(ingest.requests, "get", lambda url, timeout: Reply())
    item, source = ingest.fetch_item({"api": "a", "collection": "c", "static_items": "https://x"}, SCENE)
    assert item["id"] == SCENE and source.startswith("https://x/")


def test_config_hash_follows_the_file(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("event_id: a\n")
    first = load(p)["config_hash"]
    p.write_text("event_id: b\n")
    assert load(p)["config_hash"] != first


@pytest.mark.parametrize("status, calls", [(503, 3), (404, 1)])
def test_download_retries_temporary_errors_only(monkeypatch, status, calls):
    seen = []

    def get(url, timeout):
        seen.append(url)
        r = requests.Response()
        r.status_code = 200 if len(seen) == 3 else status
        return r

    monkeypatch.setattr(ingest.requests, "get", get)
    monkeypatch.setattr(ingest.time, "sleep", lambda s: None)
    if status == 404:
        with pytest.raises(requests.HTTPError):
            ingest.download("https://x")
    else:
        assert ingest.download("https://x").status_code == 200
    assert len(seen) == calls
