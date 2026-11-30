"""Settings. Everything secret or machine-specific comes from the environment / a `.env` file.

Never put keys in code. `.env` is git-ignored; `.env.example` lists every variable.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_VIDEOS_DIR = REPO_ROOT / "test_videos"
DEMO_VIDEO = TEST_VIDEOS_DIR / "demo.mp4"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Language model (words only: tips, commentary, "Ask the referee"). Optional.
    openrouter_api_key: str = ""
    openrouter_model: str = "anthropic/claude-haiku-4.5"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_timeout: float = (
        8.0  # seconds to wait for one answer before giving up (the system carries on without it)
    )

    # Ratings (Glicko-2). The starting values are the published defaults; these three are the ones worth tuning.
    rating_tau: float = 0.5  # how fast a player's volatility may change (0.3 to 1.2; lower = steadier)
    rating_provisional_rd: float = 110.0  # a rating is "provisional" while its uncertainty is above this
    rating_period_days: float = 1.0  # idle time grows a rating's uncertainty by this much per period

    # Security
    staff_pin: str = ""

    # Hosting
    public_base_url: str = "http://localhost:8000"

    # Storage
    database_url: str = "sqlite:///data/loopool.db"
    data_dir: Path = Path("data")

    # Vision
    detector: str = "classical"  # "classical" (no model needed) or "yolo" (uses yolo_model_path)
    yolo_model_path: Path = Path("models/pool-balls.pt")
    ball_set: str = "standard"  # which colours are which numbers: "standard" or "pink" (see vision/ballid.py)

    # Email (optional: an empty smtp_host means no emails are sent)
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_security: str = "starttls"  # "starttls" (port 587), "ssl" (port 465) or "none" (a local test server)
    smtp_from: str = "Loopool <no-reply@example.com>"

    @property
    def data_path(self) -> Path:
        """The data directory as an absolute path (a relative DATA_DIR is relative to the repository)."""
        return self.data_dir if self.data_dir.is_absolute() else REPO_ROOT / self.data_dir

    @property
    def email_enabled(self) -> bool:
        return bool(self.smtp_host)

    @property
    def llm_enabled(self) -> bool:
        return bool(self.openrouter_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
