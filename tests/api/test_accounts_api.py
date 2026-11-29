"""Accounts over the API: the password travels in the body of a POST (never in a URL), and guessing is throttled."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from loopool.api.runtime import Runtime
from loopool.config import Settings
from loopool.db.store import Store
from loopool.main import create_app

from ..camera.test_camera import Clock


@pytest.fixture
def client(tmp_path):
    rt = Runtime(
        settings=Settings(_env_file=None, data_dir=tmp_path), store=Store("sqlite://"), clock=Clock()
    )
    with TestClient(create_app(rt)) as c:
        yield c


def post(client, action, **body):
    return client.post(f"/api/pool/{action}", json=body).json()


def test_an_account_is_made_logged_in_to_and_used_to_join_with_a_token(client):
    made = post(client, "account_create", email="zed@example.com", password="secret99", name="Zed")
    assert made["ok"] and made["account"]["token"]
    login = post(client, "account_login", email="zed@example.com", password="secret99")
    assert login["ok"] and login["account"]["token"] != made["account"]["token"]
    assert not post(client, "join", name="Zoe", email="zed@example.com")["ok"]
    joined = post(client, "join", name="Zoe", email="zed@example.com", token=login["account"]["token"])
    assert joined["ok"] and joined["me"]["name"] == "Zoe"


def test_the_state_never_contains_a_password_hash_or_token(client):
    made = post(client, "account_create", email="zed@example.com", password="secret99", name="Zed")
    state = client.get("/api/state").text
    assert "scrypt" not in state and made["account"]["token"] not in state and "secret99" not in state


def test_guessing_a_password_is_throttled_per_email_and_other_emails_are_not_affected(client):
    post(client, "account_create", email="zed@example.com", password="secret99", name="Zed")
    codes = [
        post(client, "account_login", email="zed@example.com", password=f"guess{i:03d}").get("code")
        for i in range(14)
    ]
    assert (
        codes[:9] == [401] * 9 and codes[-1] == 429
    )  # ten tries a minute (the creation counted as one), then refused
    refused = post(
        client, "account_login", email="zed@example.com", password="secret99"
    )  # even the right one, for now
    assert not refused["ok"] and refused["code"] == 429 and "Too many tries" in refused["error"]
    assert post(client, "account_create", email="amy@example.com", password="secret99", name="Amy")["ok"]


def test_a_throttled_request_changes_nothing_and_the_state_is_still_served(client):
    for i in range(12):
        post(client, "account_login", email="x@example.com", password=f"guess{i:03d}")
    r = post(client, "account_login", email="x@example.com", password="secret99")
    assert r["code"] == 429 and "tables" in r  # the public state comes with the refusal, like every refusal
