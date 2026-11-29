from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from loopool.config import Settings, get_settings
from loopool.main import create_app

from .conftest import write_synthetic_video

# A 2:1 table inside the 64x48 synthetic picture, clicked in a scrambled order.
CORNERS = [[60, 38], [4, 10], [60, 10], [4, 38]]


def make_client(tmp_path: Path, pin: str = "") -> TestClient:
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, data_dir=tmp_path, staff_pin=pin
    )
    return TestClient(app)


@pytest.fixture
def client(tmp_path) -> TestClient:
    return make_client(tmp_path)


@pytest.fixture
def with_source(client, tmp_path) -> TestClient:
    video = write_synthetic_video(tmp_path / "cam.avi", frames=60, fps=30)
    r = client.put("/api/tables/T1/source", json={"kind": "file", "path": str(video)})
    assert r.status_code == 200, r.text
    return client


def body(**over) -> dict:
    return {"corners": CORNERS, "table_size": "7ft", "image_size": [64, 48], **over}


def test_table_sizes(client):
    j = client.get("/api/table-sizes").json()
    assert j["7ft"] == {"length_cm": 193.0, "width_cm": 96.5}
    assert set(j) == {"7ft", "8ft", "9ft"}


def test_calibrate_page_is_served(client):
    r = client.get("/calibrate")
    assert r.status_code == 200 and "Table calibration" in r.text


# ---------- calibration ----------
def test_nothing_saved_yet(client):
    assert client.get("/api/tables/T1/calibration").json() == {
        "calibrated": False,
        "calibration": None,
        "table_size": None,
        "problems": [],
    }


def test_save_orders_the_corners_and_reads_back(client, tmp_path):
    r = client.put("/api/tables/t1/calibration", json=body())
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["calibrated"] and j["table_size"] == "7ft" and j["problems"] == []
    assert j["calibration"]["corners_px"] == [
        [4, 10],
        [60, 10],
        [60, 38],
        [4, 38],
    ]  # top-left, top-right, bottom-right, bottom-left
    assert client.get("/api/tables/T1/calibration").json() == j
    assert (tmp_path / "calibration" / "T1.json").is_file()
    assert client.get("/api/tables/T2/calibration").json()["calibrated"] is False


def test_custom_table_dimensions(client):
    r = client.put("/api/tables/T1/calibration", json=body(table_size={"length_cm": 200, "width_cm": 100}))
    assert r.status_code == 200
    assert r.json()["table_size"] == "custom"


def test_rotate_changes_the_origin_corner(client):
    j = client.put("/api/tables/T1/calibration", json=body(rotate=2)).json()
    assert j["calibration"]["corners_px"][0] == [60, 38]


def test_wrong_shape_is_refused_with_reasons_and_nothing_is_saved(client, tmp_path):
    square = [[10, 5], [40, 5], [40, 35], [10, 35]]
    r = client.put("/api/tables/T1/calibration", json=body(corners=square))
    assert r.status_code == 422
    assert any("table is" in p for p in r.json()["detail"]["problems"])
    assert not (tmp_path / "calibration").exists()


@pytest.mark.parametrize(
    "payload",
    [
        body(table_size="12ft"),
        body(corners=[[1, 1], [1, 1], [5, 5], [9, 1]]),
    ],
)
def test_bad_input_is_a_422_not_a_crash(client, payload):
    assert client.put("/api/tables/T1/calibration", json=payload).status_code == 422


def test_three_corners_is_a_validation_error(client):
    assert client.put("/api/tables/T1/calibration", json=body(corners=CORNERS[:3])).status_code == 422


def test_bad_table_id(client):
    assert client.get("/api/tables/T1;x/calibration").status_code == 400


# ---------- staff PIN ----------
def test_staff_pin_guards_writes_but_not_reads(tmp_path):
    c = make_client(tmp_path, pin="4321")
    assert c.put("/api/tables/T1/calibration", json=body()).status_code == 401
    assert (
        c.put("/api/tables/T1/calibration", json=body(), headers={"X-Staff-Pin": "0000"}).status_code == 401
    )
    assert (
        c.put("/api/tables/T1/calibration", json=body(), headers={"X-Staff-Pin": "4321"}).status_code == 200
    )
    assert c.get("/api/tables/T1/calibration").status_code == 200
    assert c.put("/api/tables/T1/source", json={"kind": "file", "path": "x"}).status_code == 401
    assert c.post("/api/tables/T1/calibration/preview", json=body()).status_code == 401


# ---------- camera source ----------
def test_no_source_yet(client):
    assert client.get("/api/tables/T1/source").json() == {"source": None, "info": None}
    assert client.get("/api/tables/T1/calibration/frame.jpg").status_code == 404


def test_source_must_be_inside_the_allowed_folders(client):
    assert client.put("/api/tables/T1/source", json={"kind": "file", "path": "/etc/hosts"}).status_code == 400
    assert (
        client.put("/api/tables/T1/source", json={"kind": "file", "path": "../../etc/hosts"}).status_code
        == 400
    )


def test_missing_video_is_a_404(client, tmp_path):
    r = client.put("/api/tables/T1/source", json={"kind": "file", "path": str(tmp_path / "nope.avi")})
    assert r.status_code == 404


def test_unsupported_source_kind(client, tmp_path):
    video = write_synthetic_video(tmp_path / "cam.avi")
    r = client.put("/api/tables/T1/source", json={"kind": "rtsp", "path": str(video)})
    assert r.status_code == 422


def test_not_a_video_file_is_refused(client, tmp_path):
    bad = tmp_path / "bad.avi"
    bad.write_bytes(b"not a video")
    assert client.put("/api/tables/T1/source", json={"kind": "file", "path": str(bad)}).status_code == 422


def test_source_info(with_source):
    j = with_source.get("/api/tables/T1/source").json()
    assert j["info"]["width"] == 64 and j["info"]["height"] == 48
    assert j["info"]["duration_s"] == pytest.approx(2.0)


def test_the_source_says_whether_saved_detections_sit_beside_the_recording(with_source, tmp_path):
    assert with_source.get("/api/tables/T1/source").json()["detections"] is None
    (tmp_path / "cam.detections.json.gz").write_bytes(b"x")  # (only its presence matters here)
    got = with_source.get("/api/tables/T1/source").json()
    assert got["detections"] == str(tmp_path / "cam.detections.json.gz")
    assert (
        with_source.put("/api/tables/T1/source", json={"kind": "file", "path": got["source"]["path"]}).json()[
            "detections"
        ]
        == got["detections"]
    )


def test_frame_is_a_jpeg_at_the_original_size(with_source):
    r = with_source.get("/api/tables/T1/calibration/frame.jpg", params={"t": 1.0})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (48, 64, 3)
    later = cv2.imdecode(
        np.frombuffer(
            with_source.get("/api/tables/T1/calibration/frame.jpg", params={"t": 1.9}).content, np.uint8
        ),
        1,
    )
    assert later.mean() > img.mean() > 0  # frames get brighter with time in the synthetic video


def test_frame_past_the_end_is_a_404(with_source):
    assert with_source.get("/api/tables/T1/calibration/frame.jpg", params={"t": 99}).status_code == 404


def test_preview_returns_the_top_down_view(with_source):
    r = with_source.post("/api/tables/T1/calibration/preview", json=body(t=0.5))
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert json.loads(r.headers["x-corners"]) == [[4, 10], [60, 10], [60, 38], [4, 38]]
    img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    # 7 ft table plus an 8 cm margin each side, at 4 px/cm
    assert img.shape[:2] == (round((96.5 + 16) * 4), round((193 + 16) * 4))


def test_preview_with_bad_corners_explains_why(with_source):
    r = with_source.post(
        "/api/tables/T1/calibration/preview", json=body(corners=[[10, 5], [40, 5], [40, 35], [10, 35]])
    )
    assert r.status_code == 422 and r.json()["detail"]["problems"]


def test_video_copied_next_to_the_data_dir_is_allowed(client, tmp_path):
    src = write_synthetic_video(tmp_path / "orig.avi")
    sub = tmp_path / "clips"
    sub.mkdir()
    shutil.copy(src, sub / "c.avi")
    assert (
        client.put("/api/tables/T1/source", json={"kind": "file", "path": str(sub / "c.avi")}).status_code
        == 200
    )
