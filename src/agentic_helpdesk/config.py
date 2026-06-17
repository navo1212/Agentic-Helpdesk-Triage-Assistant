from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    project_root: Path = Path(__file__).resolve().parents[2]
    data_file: Path = project_root / "data" / "knowledge_base.json"
    model_name: str = os.getenv("HELPDESK_MODEL", "gpt-4o-mini")
    temperature: float = float(os.getenv("HELPDESK_TEMPERATURE", "0"))
    max_retries: int = int(os.getenv("HELPDESK_MAX_RETRIES", "2"))
    confidence_threshold: float = float(os.getenv("HELPDESK_CONFIDENCE_THRESHOLD", "0.65"))
    risk_threshold: float = float(os.getenv("HELPDESK_RISK_THRESHOLD", "0.55"))


def get_settings() -> Settings:
    return Settings()
