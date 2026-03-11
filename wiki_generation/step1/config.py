from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import yaml


DEFAULT_STEP1_CONFIG_PATH = Path("config/step1.yml")


@dataclass(slots=True, frozen=True)
class Step1Config:
    """Runtime configuration for Step 1 pipeline."""

    rapidapi_key: str
    openai_api_key: str
    rapidapi_host: str = "real-time-web-search.p.rapidapi.com"
    openweb_base_url: str = "https://real-time-web-search.p.rapidapi.com"
    openweb_search_path: str = "/search"
    search_num_results: int = 10
    search_start: int = 0
    search_gl: str = "us"
    search_hl: str = "en"
    search_fetch_ai_overviews: bool = False
    search_nfpr: int = 0
    search_return_video_thumbnail: bool = False
    search_deduplicate: bool = False
    search_concurrency: int = 2
    search_rate_limit_rps: float = 6.0
    search_retry_max_attempts: int = 4
    search_retry_base_delay_s: float = 1.0
    search_retry_backoff_factor: float = 2.0
    search_retry_max_delay_s: float = 12.0
    http_timeout_s: int = 30
    user_agent: str = "wiki-generation-step1/0.1"
    crawl_timeout_s: int = 25
    crawl_timeout_buffer_s: int = 10
    crawl_retry_max: int = 2
    crawl_delay_before_return_html_s: float = 2.0
    crawl_concurrency: int = 4
    preprocess_excluded_tags: tuple[str, ...] = (
        "header",
        "footer",
        "nav",
        "aside",
        "script",
        "style",
        "noscript",
    )
    preprocess_excluded_selector: str = (
        "section.references, div.references, ol.references, ul.references, #references, "
        ".references, .reflist, [id*='reference'], [class*='reference'], "
        "[role='navigation'], .menu, .navbar, .navigation, .breadcrumb, .toc, #toc, "
        ".sidebar, section.hero, .hero, #hero, .landing, [id*='landing'], [class*='landing']"
    )
    preprocess_remove_overlay_elements: bool = True
    llm_model: str = "gpt-5-mini"
    llm_provider: str = ""
    llm_timeout_s: int = 30
    llm_temperature: float = 0.2
    llm_max_completion_tokens: int = 1200
    llm_input_format: str = "cleaned_html"
    llm_chunk_token_threshold: int = 2048
    llm_overlap_rate: float = 0.1
    llm_word_token_rate: float = 1.3
    llm_apply_chunking: bool = True
    llm_min_content_chars: int = 300
    snippet_min_sentences: int = 1
    snippet_max_sentences: int = 6

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "Step1Config":
        """Load configuration from YAML + environment variables."""
        load_dotenv()

        config_path = Path(path or os.getenv("STEP1_CONFIG_PATH", DEFAULT_STEP1_CONFIG_PATH))
        payload = _load_yaml_config(config_path)

        credentials = payload.get("credentials")
        if not isinstance(credentials, dict):
            credentials = {}

        rapidapi_env_var = _as_str(credentials.get("rapidapi_key_env"), default="RAPIDAPI_KEY")
        openai_env_var = _as_str(credentials.get("openai_api_key_env"), default="OPENAI_API_KEY")

        rapidapi_key = (os.getenv(rapidapi_env_var) or "").strip()
        openai_api_key = (os.getenv(openai_env_var) or "").strip()

        missing: list[str] = []
        if not rapidapi_key:
            missing.append(rapidapi_env_var)
        if not openai_api_key:
            missing.append(openai_env_var)
        if missing:
            joined = ", ".join(missing)
            raise ValueError(f"Missing required env vars: {joined}")

        return cls(
            rapidapi_key=rapidapi_key,
            openai_api_key=openai_api_key,
            rapidapi_host=_as_str(
                _dig(payload, "rapidapi_host"),
                default="real-time-web-search.p.rapidapi.com",
            ),
            openweb_base_url=_as_str(
                _dig(payload, "openweb_base_url"),
                default="https://real-time-web-search.p.rapidapi.com",
            ),
            openweb_search_path=_as_str(_dig(payload, "openweb_search_path"), default="/search"),
            search_num_results=_as_int(_dig(payload, "search", "num_results"), default=10),
            search_start=_as_int(_dig(payload, "search", "start"), default=0),
            search_gl=_as_str(_dig(payload, "search", "gl"), default="us"),
            search_hl=_as_str(_dig(payload, "search", "hl"), default="en"),
            search_fetch_ai_overviews=_as_bool(
                _dig(payload, "search", "fetch_ai_overviews"), default=False
            ),
            search_nfpr=_as_int(_dig(payload, "search", "nfpr"), default=0),
            search_return_video_thumbnail=_as_bool(
                _dig(payload, "search", "return_video_thumbnail"), default=False
            ),
            search_deduplicate=_as_bool(
                _dig(payload, "search", "deduplicate"), default=False
            ),
            search_concurrency=_as_int(
                _dig(payload, "search", "concurrency"), default=2
            ),
            search_rate_limit_rps=_as_float(
                _dig(payload, "search", "rate_limit_rps"), default=6.0
            ),
            search_retry_max_attempts=_as_int(
                _dig(payload, "search", "retry_max_attempts"), default=4
            ),
            search_retry_base_delay_s=_as_float(
                _dig(payload, "search", "retry_base_delay_s"), default=1.0
            ),
            search_retry_backoff_factor=_as_float(
                _dig(payload, "search", "retry_backoff_factor"), default=2.0
            ),
            search_retry_max_delay_s=_as_float(
                _dig(payload, "search", "retry_max_delay_s"), default=12.0
            ),
            http_timeout_s=_as_int(_dig(payload, "network", "http_timeout_s"), default=30),
            user_agent=_as_str(
                _dig(payload, "network", "user_agent"),
                default="wiki-generation-step1/0.1",
            ),
            crawl_timeout_s=_as_int(_dig(payload, "crawl", "timeout_s"), default=25),
            crawl_timeout_buffer_s=_as_int(
                _dig(payload, "crawl", "timeout_buffer_s"), default=10
            ),
            crawl_retry_max=_as_int(_dig(payload, "crawl", "retry_max"), default=2),
            crawl_delay_before_return_html_s=_as_float(
                _dig(payload, "crawl", "delay_before_return_html_s"), default=2.0
            ),
            crawl_concurrency=_as_int(_dig(payload, "crawl", "concurrency"), default=4),
            preprocess_excluded_tags=tuple(
                _as_str_list(
                    _dig(payload, "preprocess", "excluded_tags"),
                    default=[
                        "header",
                        "footer",
                        "nav",
                        "aside",
                        "script",
                        "style",
                        "noscript",
                    ],
                )
            ),
            preprocess_excluded_selector=_as_str(
                _dig(payload, "preprocess", "excluded_selector"),
                default=(
                    "section.references, div.references, ol.references, ul.references, #references, "
                    ".references, .reflist, [id*='reference'], [class*='reference'], "
                    "[role='navigation'], .menu, .navbar, .navigation, .breadcrumb, .toc, #toc, "
                    ".sidebar, section.hero, .hero, #hero, .landing, [id*='landing'], "
                    "[class*='landing']"
                ),
            ),
            preprocess_remove_overlay_elements=_as_bool(
                _dig(payload, "preprocess", "remove_overlay_elements"), default=True
            ),
            llm_model=(os.getenv("STEP1_LLM_MODEL") or "").strip()
            or _as_str(_dig(payload, "llm", "model"), default="gpt-5-mini"),
            llm_provider=_as_str(_dig(payload, "llm", "provider"), default=""),
            llm_timeout_s=_as_int(_dig(payload, "llm", "timeout_s"), default=30),
            llm_temperature=_as_float(_dig(payload, "llm", "temperature"), default=0.2),
            llm_max_completion_tokens=_as_int(
                _dig(payload, "llm", "max_completion_tokens"), default=1200
            ),
            llm_input_format=_as_str(
                _dig(payload, "llm", "input_format"), default="cleaned_html"
            ),
            llm_chunk_token_threshold=_as_int(
                _dig(payload, "llm", "chunk_token_threshold"), default=2048
            ),
            llm_overlap_rate=_as_float(_dig(payload, "llm", "overlap_rate"), default=0.1),
            llm_word_token_rate=_as_float(
                _dig(payload, "llm", "word_token_rate"), default=1.3
            ),
            llm_apply_chunking=_as_bool(
                _dig(payload, "llm", "apply_chunking"), default=True
            ),
            llm_min_content_chars=_as_int(
                _dig(payload, "llm", "min_content_chars"), default=300
            ),
            snippet_min_sentences=_as_int(
                _dig(payload, "llm", "snippet_min_sentences"), default=1
            ),
            snippet_max_sentences=_as_int(
                _dig(payload, "llm", "snippet_max_sentences"), default=6
            ),
        )

    @classmethod
    def from_env(cls) -> "Step1Config":
        """Backward-compatible alias for loading config."""
        return cls.from_yaml()


def _load_yaml_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Step1 config file not found: {path}. Create it or set STEP1_CONFIG_PATH."
        )

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid Step1 config format in {path}: expected a mapping/object.")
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
        result = value.strip()
        return result or default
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


def _as_str_list(value: Any, *, default: list[str]) -> list[str]:
    if value is None:
        return default
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if item is None:
                continue
            if isinstance(item, str):
                cleaned = item.strip()
                if cleaned:
                    out.append(cleaned)
            else:
                out.append(str(item))
        return out or default
    if isinstance(value, str):
        cleaned_items = [part.strip() for part in value.split(",") if part.strip()]
        return cleaned_items or default
    return default
