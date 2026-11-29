"""The app page the server serves (`/pool-app`, built from source/src by `node source/build.js`): it must carry the rating
display for Glicko-2, and it must be the page built from the current source."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from loopool.api.runtime import Runtime
from loopool.config import Settings
from loopool.db.store import Store
from loopool.main import create_app

from ..camera.test_camera import Clock

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def client(tmp_path):
    rt = Runtime(
        settings=Settings(_env_file=None, data_dir=tmp_path), store=Store("sqlite://"), clock=Clock()
    )
    with TestClient(create_app(rt)) as c:
        yield c


def test_the_page_shows_provisional_marks_and_win_chances_and_no_longer_says_elo_or_1200(client):
    page = client.get("/pool-app").text
    assert "function rtg(x)" in page and "function odds(t, side)" in page and "% to win" in page
    assert "Elo rating" not in page and "Elo ratings" not in page
    assert "Everyone starts at 1200" not in page
    assert (
        page.count("Everyone starts at ${st.rules.startRating || 1200}") == 2
    )  # the demo engine has no startRating


def test_the_state_says_what_a_new_player_starts_at(client):
    assert client.get("/api/state").json()["rules"]["startRating"] == 1500


@pytest.mark.parametrize("name", ["app.js", "player.js"])
def test_the_served_page_is_built_from_the_current_source(client, name):
    """Edit source/src and forget `node source/build.js`: this fails. (Every function and template line of the two files
    that this phase touched must appear verbatim in the page.)"""
    page = client.get("/pool-app").text
    source = (ROOT / "source" / "src" / name).read_text()
    missing = [
        line.strip()
        for line in source.splitlines()
        if re.search(r"rtg\(|odds\(|startRating", line) and line.strip() not in page
    ]
    assert missing == []
