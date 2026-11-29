"""Accounts: the server hashes passwords itself, a login hands out a token, and the token (not the password) is what a
phone keeps and shows to join."""

from __future__ import annotations

import pytest

from loopool.domain import auth
from loopool.domain.actions import handle
from loopool.domain.state import new_venue_state

NOW = 1_700_000_000_000


# ------------------------------------------------------------------ the hash
def test_a_password_is_stored_as_a_salted_slow_hash_that_checks_out_only_for_that_password():
    h = auth.hash_password("correct horse")
    assert h.startswith("scrypt$16384$8$1$") and "correct horse" not in h
    assert auth.verify_password("correct horse", h)
    for wrong in ("correct hors", "Correct horse", "", "correct horse "):
        assert not auth.verify_password(wrong, h)


def test_two_hashes_of_the_same_password_differ_because_each_has_its_own_salt():
    a, b = auth.hash_password("same password"), auth.hash_password("same password")
    assert a != b and auth.verify_password("same password", a) and auth.verify_password("same password", b)


@pytest.mark.parametrize(
    "junk",
    ["", "garbage", "scrypt$1$2$3", "md5$16384$8$1$AAAA$AAAA", "scrypt$x$8$1$AAAA$AAAA", "scrypt$16384$8$1$!!$!!",
     "scrypt$0$0$0$AAAA$AAAA", "scrypt$16384$8$1$AAAA$AAAA$extra", "a" * 10_000, None, 42],
)  # fmt: skip
def test_an_unreadable_stored_hash_is_just_not_a_match(junk):
    assert auth.verify_password("anything", junk) is False  # type: ignore[arg-type]


def test_unicode_passwords_work():
    h = auth.hash_password("pässwörd-日本語")
    assert auth.verify_password("pässwörd-日本語", h) and not auth.verify_password("passwörd-日本語", h)


# ------------------------------------------------------------------ tokens
def test_a_token_is_random_and_only_its_digest_is_kept():
    acct: dict = {}
    t1, t2 = auth.add_token(acct), auth.add_token(acct)
    assert t1 != t2 and len(t1) >= 40
    assert t1 not in str(acct) and t2 not in str(acct)  # only digests
    assert auth.has_token(acct, t1) and auth.has_token(acct, t2)
    assert not auth.has_token(acct, "nope") and not auth.has_token(acct, "") and not auth.has_token({}, t1)


def test_only_the_five_newest_sessions_are_kept():
    acct: dict = {}
    tokens = [auth.add_token(acct) for _ in range(7)]
    assert [auth.has_token(acct, t) for t in tokens] == [False, False, True, True, True, True, True]


# ------------------------------------------------------------------ the actions
def create(s, email="zed@example.com", password="secret99", name="Zed", at=NOW):
    return handle(s, "account_create", {"email": email, "password": password, "name": name}, at)


def test_creating_an_account_answers_with_a_token_and_stores_only_a_hash():
    s = new_venue_state()
    out = create(s)
    acct = out.response["account"]
    assert out.ok and acct["name"] == "Zed" and acct["email"] == "zed@example.com" and acct["token"]
    stored = s.accounts["zed@example.com"]
    assert (
        stored["hash"].startswith("scrypt$")
        and "secret99" not in str(stored)
        and acct["token"] not in str(stored)
    )
    assert "password" not in str(out.response)  # nothing echoes the password back


def test_logging_in_checks_the_password_and_hands_out_a_new_token():
    s = new_venue_state()
    first = create(s).response["account"]["token"]
    bad = handle(s, "account_login", {"email": "zed@example.com", "password": "secret98"}, NOW + 1)
    assert not bad.ok and bad.response["code"] == 401 and "don't match" in bad.response["error"]
    good = handle(s, "account_login", {"email": "ZED@example.com", "password": "secret99"}, NOW + 2)
    token = good.response["account"]["token"]
    assert good.ok and token != first
    assert auth.has_token(s.accounts["zed@example.com"], first) and auth.has_token(
        s.accounts["zed@example.com"], token
    )


def test_the_rules_for_an_account_are_unchanged_where_the_user_sees_them():
    s = new_venue_state()
    assert (
        "Choose a password of at least 6"
        in handle(s, "account_create", {"email": "a@b.co", "password": "short", "name": "X"}, NOW).response[
            "error"
        ]
    )
    assert (
        "Choose a password of at least 6"
        in handle(s, "account_login", {"email": "a@b.co", "password": ""}, NOW).response["error"]
    )
    assert (
        "Choose a password"
        in handle(s, "account_create", {"email": "a@b.co", "password": "x" * 201, "name": "X"}, NOW).response[
            "error"
        ]
    )
    assert (
        "Enter the email"
        in handle(s, "account_create", {"email": "bad", "password": "secret99", "name": "X"}, NOW).response[
            "error"
        ]
    )
    assert (
        "Please enter your name"
        in handle(
            s, "account_create", {"email": "a@b.co", "password": "secret99", "name": " "}, NOW
        ).response["error"]
    )
    create(s)
    again = create(s)
    assert not again.ok and again.response["code"] == 409
    assert not handle(s, "account_login", {"email": "nobody@example.com", "password": "secret99"}, NOW).ok


def test_the_old_phone_side_hash_is_not_a_way_in():
    """The credential is the password. A request that carries the old `hash` field and no password is refused."""
    s = new_venue_state()
    create(s)
    out = handle(
        s, "account_login", {"email": "zed@example.com", "hash": auth.hash_password("secret99")}, NOW
    )
    assert not out.ok
    joined = handle(s, "join", {"name": "Zoe", "email": "zed@example.com", "hash": "anything"}, NOW)
    assert not joined.ok and joined.response["code"] == 401


def test_joining_with_an_account_email_needs_the_password_or_a_token_from_a_login():
    s = new_venue_state()
    token = create(s).response["account"]["token"]
    refused = handle(s, "join", {"name": "Zoe", "email": "zed@example.com"}, NOW + 1)
    assert (
        not refused.ok and refused.response["code"] == 401 and "Log in to join" in refused.response["error"]
    )
    assert not handle(s, "join", {"name": "Zoe", "email": "zed@example.com", "token": "wrong"}, NOW + 2).ok
    assert not handle(
        s, "join", {"name": "Zoe", "email": "zed@example.com", "password": "secret98"}, NOW + 3
    ).ok
    by_token = handle(s, "join", {"name": "Zoe", "email": "zed@example.com", "token": token}, NOW + 4)
    assert by_token.ok and by_token.response["me"]["name"] == "Zoe"
    s2 = new_venue_state()
    create(s2)
    by_password = handle(
        s2, "join", {"name": "Zoe", "email": "zed@example.com", "password": "secret99"}, NOW + 5
    )
    assert by_password.ok


def test_a_token_from_one_account_does_not_open_another():
    s = new_venue_state()
    a = create(s, "a@example.com", name="A").response["account"]["token"]
    create(s, "b@example.com", name="B")
    assert not handle(s, "join", {"name": "Bee", "email": "b@example.com", "token": a}, NOW + 1).ok


def test_joining_without_an_email_or_with_an_email_that_has_no_account_needs_nothing():
    s = new_venue_state()
    assert handle(s, "join", {"name": "Ann"}, NOW).ok
    assert handle(s, "join", {"name": "Bob", "email": "bob@example.com"}, NOW + 1).ok
