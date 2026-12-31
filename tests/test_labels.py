"""Offline tests for sampling, the labelling page and scoring."""

import json
import re

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from burnscar import labels

CFG = {"event_id": "e", "label": {"tie_break": "highest", "chip_px": 8}}


def test_sample_is_balanced_repeatable_and_stays_inside():
    candidate = np.zeros((60, 60), bool)
    candidate[:30] = True
    allowed = np.ones((60, 60), bool)
    allowed[:, :10] = False
    p = labels.draw_points(candidate, allowed, 200, 1)
    assert p.groupby(["stratum", "split"]).size().tolist() == [50] * 4
    assert (candidate[p["row"], p["col"]] == (p["stratum"] == "candidate")).all()
    assert allowed[p["row"], p["col"]].all()
    assert not p.duplicated(["row", "col"]).any()
    assert p.equals(labels.draw_points(candidate, allowed, 200, 1))
    assert p["stratum"].iloc[:100].nunique() == 2  # order does not reveal the stratum


def test_points_text_is_the_same_on_every_system(monkeypatch):
    points = pd.DataFrame({"point_id": ["p001"], "row": [1]})
    monkeypatch.setattr("os.linesep", "\r\n")
    assert labels.points_csv(points) == "point_id,row\np001,1\n"


def test_known_scores():
    got = labels.score(np.array([1, 1, 1, 0, 0], bool), np.array([1, 1, 0, 1, 0], bool))
    assert got["f1"] == pytest.approx(2 / 3)
    assert got["iou"] == pytest.approx(0.5)
    assert got["precision"] == pytest.approx(2 / 3) and got["recall"] == pytest.approx(2 / 3)


def labelled(tuning, test):
    rows = [("tuning", i, a) for i, a in enumerate(tuning)] + [("test", i, a) for i, a in enumerate(test)]
    return pd.DataFrame([{"split": s, "row": 0, "col": c, "burned": a} for s, c, a in rows])


def test_choice_uses_tuning_points_only():
    by_t = {0.1: np.array([[1, 1, 1, 0]], bool), 0.3: np.array([[1, 0, 0, 0]], bool)}
    # Tuning favours 0.1; the test labels would favour 0.3.
    rows, chosen = labels.score_thresholds(CFG, labelled(["yes", "yes", "yes", "no"], ["yes", "no", "no", "no"]), by_t, "r")
    assert chosen == 0.1
    test_rows = [r for r in rows if r["test_set"] == "brasilia_test"]
    assert len(test_rows) == 1 and test_rows[0]["precision"] == pytest.approx(1 / 3)


def test_ties_take_the_highest_threshold_and_unsure_is_left_out():
    same = np.array([[1, 0, 1]], bool)
    rows, chosen = labels.score_thresholds(CFG, labelled(["yes", "no", "unsure"], ["yes", "no", "no"]), {0.1: same, 0.2: same}, "r")
    assert chosen == 0.2
    assert rows[0]["n"] == 2


def test_incomplete_labels_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(labels, "LABELS_DIR", tmp_path)
    (tmp_path / "e_points.csv").write_text("point_id,row,col,split\np001,0,0,tuning\np002,0,1,test\n")
    (tmp_path / "e_labels.csv").write_text("point_id,burned,labelled_at\np001,yes,t\n")
    with pytest.raises(labels.LabelError, match="one to one"):
        labels.load_labels(CFG)


def test_page_does_not_reveal_the_detector(tmp_path):
    scenes = []
    for role in ("before", "after"):
        for band, n in (("swir22", 20), ("nir08", 20), ("red", 40)):
            path = tmp_path / f"{role}{band}.tif"
            with rasterio.open(path, "w", driver="GTiff", dtype="uint16", count=1, width=n, height=n,
                               crs=32722, transform=from_origin(0, 400, 400 / n, 400 / n)) as d:
                d.write(np.full((n, n), 2000, "uint16"), 1)
            scenes.append({"role": role, "band": band, "path": path, "scale": 1e-4, "offset": -0.1,
                           "nodata": 0, "acquired_at": "2024-09-13T00:00:00Z"})
    points = labels.draw_points(np.tri(20, dtype=bool), np.ones((20, 20), bool), 8, 1)
    labels.write_page(CFG, points, scenes, tmp_path / "p.html")
    html = (tmp_path / "p.html").read_text()
    data = json.loads(re.search(r'id="data">(.*?)</script>', html, re.S)[1])
    assert set(data) == {"sample", "ids", "size", "columns", "dates", "before", "after"}
    assert "candidate" not in html and "tuning" not in html
