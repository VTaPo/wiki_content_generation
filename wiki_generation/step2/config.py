from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import yaml


DEFAULT_STEP2_CONFIG_PATH = Path("config/step2.yml")


@dataclass(slots=True, frozen=True)
class Step2Config:
    """Runtime configuration for Step 2 outline generation."""

    openai_api_key: str
    llm_model: str = "gpt-5-mini"
    llm_timeout_s: int = 45
    llm_temperature: float = 0.2
    llm_max_completion_tokens: int = 1800
    input_max_snippets: int = 250
    input_max_chars: int = 60_000
    max_level1_sections: int = 7
    required_main_section: str = "Essence"
    required_subsection_under_main: str = "Definition"
    repair_invalid_outline: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "Step2Config":
        """Load Step 2 configuration from YAML and environment variables."""
        load_dotenv()

        config_path = Path(path or os.getenv("STEP2_CONFIG_PATH", DEFAULT_STEP2_CONFIG_PATH))
        payload = _load_yaml_config(config_path)

        credentials = payload.get("credentials")
        if not isinstance(credentials, dict):
            credentials = {}
        openai_env_var = _as_str(
            credentials.get("openai_api_key_env"),
            default="OPENAI_API_KEY",
        )
        openai_api_key = (os.getenv(openai_env_var) or "").strip()
        if not openai_api_key:
            raise ValueError(f"Missing required env var: {openai_env_var}")

        return cls(
            openai_api_key=openai_api_key,
            llm_model=(os.getenv("STEP2_LLM_MODEL") or "").strip()
            or _as_str(_dig(payload, "llm", "model"), default="gpt-5-mini"),
            llm_timeout_s=_as_int(_dig(payload, "llm", "timeout_s"), default=45),
            llm_temperature=_as_float(_dig(payload, "llm", "temperature"), default=0.2),
            llm_max_completion_tokens=_as_int(
                _dig(payload, "llm", "max_completion_tokens"), default=1800
            ),
            input_max_snippets=_as_int(_dig(payload, "input", "max_snippets"), default=250),
            input_max_chars=_as_int(_dig(payload, "input", "max_chars"), default=60_000),
            max_level1_sections=_as_int(
                _dig(payload, "outline", "max_level1_sections"),
                default=7,
            ),
            required_main_section=_as_str(
                _dig(payload, "outline", "required_main_section"),
                default="Essence",
            ),
            required_subsection_under_main=_as_str(
                _dig(payload, "outline", "required_subsection_under_main"),
                default="Definition",
            ),
            repair_invalid_outline=_as_bool(
                _dig(payload, "outline", "repair_invalid_outline"),
                default=True,
            ),
        )


def _load_yaml_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Step2 config file not found: {path}. Create it or set STEP2_CONFIG_PATH."
        )
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid Step2 config format in {path}: expected a mapping/object.")
    return raw


def _dig(payload: dict[str, Any], *keys: str) -> Any:
    current: Any = payload
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _as_str(value: Any, *, default: str) -> str:
    if value is None:
        return default
    if isinstance(value, str):
        text = value.strip()
        return text or default
    return str(value)


def _as_int(value: Any, *, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, *, default: float) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_bool(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y", "on"}:
            return True
        if lowered in {"0", "false", "no", "n", "off"}:
            return False
        return default
    return bool(value)
