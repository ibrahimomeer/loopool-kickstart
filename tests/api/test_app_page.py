"""The app the server serves: `web/index.html` at `/` and `/pool-app`, with its stylesheet and scripts. The page talks to
this server only (same origin): `POST /api/pool/*`, a WebSocket for pushes, `/api/ask`, the camera API. These tests check
that it is all served, that nothing in it points at the old system or at demo data, and that the scripts are valid."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from loopool.api.runtime import Runtime
from loopool.config import Settings
from loopool.db.store import Store
from loopool.main import create_app

from ..camera.test_camera import Clock

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
SCRIPTS = ["camera.js", "business.js", "player.js", "app.js"]


@pytest.fixture
def client(tmp_path):
    rt = Runtime(
        settings=Settings(_env_file=None, data_dir=tmp_path), store=Store("sqlite://"), clock=Clock()
    )
    with TestClient(create_app(rt)) as c:
        yield c


def js(client, name):
    r = client.get(f"/js/{name}")
    assert r.status_code == 200 and "javascript" in r.headers["content-type"]
    return r.text


# ------------------------------------------------------------------ served
@pytest.mark.parametrize("path", ["/", "/pool-app", "/pool-app/"])
def test_the_app_is_served_at_the_root_and_at_the_address_in_qr_codes_and_emails(client, path):
    r = client.get(path)
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert r.headers["cache-control"] == "no-cache" and "<title>Loopool</title>" in r.text


def test_every_file_the_page_refers_to_is_served_from_this_server(client):
    page = client.get("/").text
    local = re.findall(r'(?:src|href)="(/[^"]+)"', page)
    assert {"/css/app.css", "/js/camera.js", "/js/business.js", "/js/player.js", "/js/app.js"} <= set(local)
    for url in local:
        r = client.get(url)
        assert r.status_code == 200 and len(r.content) > 100, url


def test_the_scripts_load_in_the_order_the_files_need(client):
    page = client.get("/").text
    order = [page.index(f'src="/js/{n}"') for n in SCRIPTS]
    assert order == sorted(order)  # app.js last: the others only use its helpers inside functions


def test_the_calibration_page_is_still_there(client):
    assert client.get("/calibrate").status_code == 200


# ------------------------------------------------------------------ nothing of the old system or of demo data
def test_nothing_in_the_app_points_at_the_old_workflow_or_at_demo_data(client):
    everything = (
        client.get("/").text + "".join(js(client, n) for n in SCRIPTS) + client.get("/css/app.css").text
    )
    assert not re.search(
        "n" + "8" + "n", everything, re.I
    )  # the name of the old workflow tool (spelled so that this file does not carry it)
    for gone in (
        "buildScript",
        "seedState",
        "SHOT_SPEC",
        "use-demo",
        "Demo data",
        "Made-up players",
        "/pool-lookup",
        "/pool-score",
    ):
        assert gone not in everything, gone
    assert (
        "/pool?action" not in everything and "pool-frame" not in everything and "pool-ask" not in everything
    )


def test_the_app_only_talks_to_this_servers_own_api(client):
    app = js(client, "app.js")
    assert "'/api/pool/'" in app and "new WebSocket(" in app and "'/api/ask'" in app
    assert "/api/tables/' + encodeURIComponent(t.id) + '/frame.jpg" in app
    assert not re.findall(
        r"https?://(?!www\.w3\.org/)", app
    )  # no hard-coded servers (the SVG namespace is not one)


# ------------------------------------------------------------------ the staff PIN, passwords, the camera
def test_the_app_asks_for_the_staff_pin_when_the_server_wants_it(client):
    page, app = client.get("/").text, js(client, "app.js")
    assert 'id="pinDlg"' in page and 'id="pinInput"' in page and 'type="password"' in page
    assert "X-Staff-Pin" in app and "Staff PIN required" in app and "sessionStorage" in app


def test_the_phone_keeps_a_token_not_a_password(client):
    player = js(client, "player.js")
    assert "hashPassword" not in player and "crypto.subtle" not in player and "SHA-256" not in player
    assert "password: pw" in player and "token: r.account.token" in player and "token: P.token" in player
    assert "hash" not in re.sub(r"hashParts|location\.hash|\.hash\b", "", player)


def test_the_camera_screen_uses_the_servers_camera_api_and_no_longer_uploads_pictures(client):
    cam = js(client, "camera.js")
    for part in ("/api/tables/", "/source", "/calibration", "/camera", "'/calibrate?table='", "frame.jpg"):
        assert part in cam, part
    assert "getUserMedia" not in cam and "FormData" not in cam and "pool-score" not in cam
    assert "CameraView.mount(el, { table: 'T1' })" in js(client, "business.js")


# ------------------------------------------------------------------ the rating and queue display (Phases 7 and 8)
def test_the_page_shows_provisional_marks_and_win_chances_and_no_longer_says_elo_or_1200(client):
    app, player = js(client, "app.js"), js(client, "player.js")
    assert "function rtg(x)" in app and "function odds(t, side)" in app and "% to win" in app
    assert "Elo rating" not in app + player and "Elo ratings" not in app + player
    assert "Everyone starts at 1200" not in player
    assert player.count("Everyone starts at ${st.rules.startRating || 1200}") == 2


def test_the_state_says_what_a_new_player_starts_at(client):
    assert client.get("/api/state").json()["rules"]["startRating"] == 1500


def test_the_page_takes_the_queue_rule_from_the_venue_instead_of_always_saying_winner_stays(client):
    app, biz = js(client, "app.js"), js(client, "business.js")
    assert "function queueLine(st)" in app and "function keepsWinner(st)" in app
    assert "me.side === 'champ' && keepsWinner(st) ? 'YOU HOLD THE TABLE'" in app  # only where winners stay
    assert (
        "${queueLine(st)}" in app
        and "Winner stays on, ${st.rules.maxWins} wins max while people wait</li>" not in app
    )
    assert "Next match:" in app and 'data-act="biz-queuesave"' in biz and "queue_save" in biz


# ------------------------------------------------------------------ the scripts are valid JavaScript
@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.parametrize("name", SCRIPTS)
def test_each_script_parses(name):
    out = subprocess.run(["node", "--check", str(WEB / "js" / name)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
