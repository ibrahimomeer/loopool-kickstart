from __future__ import annotations

from fastapi.testclient import TestClient

from loopool import __version__
from loopool.config import Settings
from loopool.main import create_app


def test_health():
    client = TestClient(create_app())
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"ok": True, "version": __version__}


def test_settings_defaults_have_no_secrets(monkeypatch):
    for k in ("OPENROUTER_API_KEY", "STAFF_PIN", "SMTP_HOST"):
        monkeypatch.delenv(k, raising=False)
    s = Settings(_env_file=None)
    assert s.openrouter_api_key == "" and not s.llm_enabled
    assert s.staff_pin == ""
    assert not s.email_enabled


def test_settings_read_the_environment(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("SMTP_HOST", "mail.example.com")
    monkeypatch.setenv("YOLO_MODEL_PATH", "models/custom.pt")
    s = Settings(_env_file=None)
    assert s.llm_enabled and s.email_enabled
    assert str(s.yolo_model_path) == "models/custom.pt"


def test_vision_settings_defaults(monkeypatch):
    for k in ("DETECTOR", "BALL_SET"):
        monkeypatch.delenv(k, raising=False)
    s = Settings(_env_file=None)
    assert s.detector == "classical" and s.ball_set == "standard"
