"""Configuration loader that reads environment variables from .env safely."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True, slots=True)
class Settings:
    """Application settings loaded from environment variables."""

    project_root: Path
    bullion_api_url: str
    exchange_rate_api_key: str
    exchange_rate_base_url: str
    ollama_base_url: str
    ollama_model: str
    embedding_model: str
    chroma_dir: Path

    @property
    def has_exchange_api_key(self) -> bool:
        """Return True if a real ExchangeRate-API key is configured."""
        key = self.exchange_rate_api_key.strip()
        return bool(key) and key != "YOUR_API_KEY"

    @property
    def exchange_rate_url(self) -> str | None:
        """Build the USD exchange-rate endpoint URL if an API key is configured."""
        if not self.has_exchange_api_key:
            return None
        base = self.exchange_rate_base_url.rstrip("/")
        return f"{base}/{self.exchange_rate_api_key.strip()}/latest/USD"


def load_settings(override_exchange_key: str | None = None) -> Settings:
    """Load settings from realtime_market_rag/.env and process environment."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)

    chroma_setting = os.getenv("CHROMA_DIR", "chroma_db").strip() or "chroma_db"
    chroma_path = Path(chroma_setting)
    if not chroma_path.is_absolute():
        chroma_path = PROJECT_ROOT / chroma_path

    api_key = (
        override_exchange_key
        if override_exchange_key is not None
        else os.getenv("EXCHANGE_RATE_API_KEY", "")
    )

    return Settings(
        project_root=PROJECT_ROOT,
        bullion_api_url=os.getenv("BULLION_API_URL", "https://api.dharun.dev/v1/bullion").strip(),
        exchange_rate_api_key=api_key.strip(),
        exchange_rate_base_url=os.getenv(
            "EXCHANGE_RATE_BASE_URL", "https://v6.exchangerate-api.com/v6"
        ).strip(),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/"),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:3b").strip(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip(),
        chroma_dir=chroma_path,
    )
