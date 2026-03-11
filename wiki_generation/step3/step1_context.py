from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from wiki_generation.step1.url_utils import normalize_url, should_skip_url


@dataclass(slots=True, frozen=True)
class Step1Context:
    concept: str
    urls: set[str]


def load_step1_context(path: str | Path) -> Step1Context:
    """Load concept and discovered URLs from Step 1 output JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Step1 output must be a JSON object.")

    concept = (payload.get("concept") or "").strip()
    if not concept:
        raise ValueError("Step1 output is missing `concept`.")

    sources = payload.get("sources")
    if not isinstance(sources, list):
        return Step1Context(concept=concept, urls=set())

    urls: set[str] = set()
    for source in sources:
        if not isinstance(source, dict):
            continue
        url = source.get("url")
        if isinstance(url, str) and url.strip():
            normalized_url = normalize_url(url)
            if should_skip_url(normalized_url):
                continue
            urls.add(normalized_url)

    return Step1Context(concept=concept, urls=urls)
