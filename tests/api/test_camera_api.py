"""Starting, watching and stopping a table's camera over the API."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from loopool.api.runtime import Runtime
from loopool.config import Settings
from loopool.db.store import Store
from loopool.main import create_app
from loopool.vision.detections import save_detections
from loopool.vision.source import SourceSpec
from loopool.vision.store import TableStore

from ..camera.test_camera import Clock, straight_pot_frames
from ..synth import CAL

PIN = "9999"
HEAD = {"X-Staff-Pin": PIN}


@pytest.fixture
def env(tmp_path):
    settings = Settings(_env_file=None, staff_pin=PIN, data_dir=tmp_path, public_base_url="http://t")
    rt = Runtime(settings=settings, store=Store("sqlite://"), clock=Clock(), frames_dir=tmp_path / "frames")
    with TestClient(create_app(rt)) as client:
        yield client, rt, tmp_path


def prepare(tmp_path, *, calibrated=True, source=True):
    ts = TableStore(tmp_path)
    if calibrated:
        ts.save_calibration("T1", CAL)
    if source:
        rec = tmp_path / "rec.mp4"
        rec.write_bytes(b"not a real video: the detections come from the cache")
        ts.save_source("T1", SourceSpec("file", str(rec)))
    cache = tmp_path / "rec.detections.json.gz"
    save_detections(cache, straight_pot_frames())
    return str(cache)


def wait_until(pred, timeout=60.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


def test_the_camera_is_off_until_it_is_started_and_starting_needs_the_pin(env):
    client, rt, tmp = env
    cache = prepare(tmp)
    assert client.get("/api/tables/T1/camera").json()["state"] == "off"
    assert (
        client.post("/api/tables/T1/camera", json={"action": "start", "detections": cache}).status_code == 401
    )
    assert (
        client.post(
            "/api/tables/T1/camera",
            json={"action": "start", "detections": cache},
            headers={"X-Staff-Pin": "x"},
        ).status_code
        == 401
    )
    assert client.post("/api/tables/T1/camera", json={"action": "stop"}).status_code == 401


def test_a_started_camera_plays_a_recorded_shot_into_the_game(env):
    client, rt, tmp = env
    cache = prepare(tmp)
    client.get("/pool", params={"action": "start_match", "table": "T1", "players": "Lee, Sam"}, headers=HEAD)
    r = client.post("/api/tables/T1/camera", json={"action": "start", "detections": cache}, headers=HEAD)
    assert r.status_code == 200 and r.json()["table"] == "T1"
    assert wait_until(lambda: client.get("/api/tables/T1/camera").json()["state"] == "finished")
    assert client.get("/api/tables/T1/camera").json()["shots"] == 1
    game = client.get("/pool?action=state").json()["tables"][0]["game"]
    assert game["shots"][0]["potted"] == [1] and game["shots"][0]["no"] == 1


def test_a_second_start_while_running_is_refused_and_a_camera_can_be_stopped(env):
    client, rt, tmp = env
    cache = prepare(tmp)
    body = {"action": "start", "detections": cache, "speed": 1.0}  # paced at video speed: runs for ~12 s
    assert client.post("/api/tables/T1/camera", json=body, headers=HEAD).status_code == 200
    again = client.post("/api/tables/T1/camera", json=body, headers=HEAD)
    assert again.status_code == 409 and "already running" in again.json()["detail"]
    assert client.get("/pool?action=state").json()["tables"][0]["camLive"] is True
    stopped = client.post("/api/tables/T1/camera", json={"action": "stop"}, headers=HEAD).json()
    assert (
        wait_until(lambda: client.get("/api/tables/T1/camera").json()["state"] == "stopped")
        and stopped["table"] == "T1"
    )
    assert client.get("/pool?action=state").json()["tables"][0]["camLive"] is False


def test_starting_needs_a_calibration_and_a_source_and_a_real_table(env):
    client, rt, tmp = env
    body = {"action": "start"}
    assert (
        client.post("/api/tables/T1/camera", json=body, headers=HEAD).status_code == 409
    )  # no calibration yet
    prepare(tmp, source=False)
    r = client.post("/api/tables/T1/camera", json=body, headers=HEAD)
    assert r.status_code == 409 and "picture source" in r.json()["detail"]
    assert client.post("/api/tables/NOPE!/camera", json=body, headers=HEAD).status_code == 400
    assert client.get("/api/tables/bad%20id/camera").status_code == 400


def test_a_cache_file_outside_the_data_directories_is_refused(env):
    client, rt, tmp = env
    prepare(tmp)
    r = client.post(
        "/api/tables/T1/camera", json={"action": "start", "detections": "/etc/passwd"}, headers=HEAD
    )
    assert r.status_code == 400 and "inside" in r.json()["detail"]
    assert (
        client.post(
            "/api/tables/T1/camera",
            json={"action": "start", "detections": str(tmp / "missing.json.gz")},
            headers=HEAD,
        ).status_code
        == 404
    )
    assert client.post("/api/tables/T1/camera", json={"action": "dance"}, headers=HEAD).status_code == 422
    assert (
        client.post("/api/tables/T1/camera", json={"action": "start", "speed": -1}, headers=HEAD).status_code
        == 422
    )
