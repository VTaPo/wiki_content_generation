from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from wiki_generation.step1.config import Step1Config


DEFAULT_STEP3_CONFIG_PATH = Path("config/step3.yml")


@dataclass(slots=True, frozen=True)
class Step3Config:
    """Step 3 config: query generation controls + Step 1 runtime settings."""

    runtime: Step1Config
    exclude_step1_urls: bool = True
    use_concept_prefix: bool = True
    include_parent_for_subsection_query: bool = True
    query_focused_extraction: bool = True
    max_query_focuses_per_url: int = 2
    search_concurrency: int = 6
    max_sources_to_crawl: int = 120
    max_queries: int = 200
    drop_sources_without_snippets: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "Step3Config":
        config_path = Path(path or DEFAULT_STEP3_CONFIG_PATH)
        runtime = Step1Config.from_yaml(config_path)

        payload = _load_yaml(config_path)
        full = payload.get("full_collection")
        if not isinstance(full, dict):
            full = {}

        return cls(
            runtime=runtime,
            exclude_step1_urls=_as_bool(full.get("exclude_step1_urls"), default=True),
            use_concept_prefix=_as_bool(full.get("use_concept_prefix"), default=True),
            include_parent_for_subsection_query=_as_bool(
                full.get("include_parent_for_subsection_query"),
                default=True,
            ),
            query_focused_extraction=_as_bool(
                full.get("query_focused_extraction"),
                default=True,
            ),
            max_query_focuses_per_url=_as_int(
                full.get("max_query_focuses_per_url"),
                default=2,
            ),
            search_concurrency=_as_int(
                full.get("search_concurrency"),
                default=6,
            ),
            max_sources_to_crawl=_as_int(
                full.get("max_sources_to_crawl"),
                default=120,
            ),
            max_queries=_as_int(full.get("max_queries"), default=200),
            drop_sources_without_snippets=_as_bool(
                full.get("drop_sources_without_snippets"),
                default=True,
            ),
        )


def _load_yaml(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid Step3 config format in {path}: expected object mapping.")
    return raw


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


def _as_int(value: Any, *, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
