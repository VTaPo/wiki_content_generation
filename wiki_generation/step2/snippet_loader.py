from __future__ import annotations

import json
from pathlib import Path

from .models import Step1SnippetCorpus


def load_step1_corpus(path: str | Path) -> Step1SnippetCorpus:
    """Load and flatten extracted snippets from Step 1 output JSON."""
    json_path = Path(path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Step 1 output must be a JSON object.")

    concept = (payload.get("concept") or "").strip()
    if not concept:
        raise ValueError("Step 1 output is missing `concept`.")

    sources = payload.get("sources")
    if not isinstance(sources, list):
        raise ValueError("Step 1 output is missing `sources` list.")

    snippets: list[str] = []
    seen: set[str] = set()
    source_with_snippets_count = 0

    for source in sources:
        if not isinstance(source, dict):
            continue
        raw_list = source.get("extracted_snippets")
        if not isinstance(raw_list, list):
            continue

        local_added = 0
        for raw_item in raw_list:
            if not isinstance(raw_item, str):
                continue
            cleaned = " ".join(raw_item.split())
            if not cleaned:
                continue
            key = cleaned.casefold()
            if key in seen:
                continue
            seen.add(key)
            snippets.append(cleaned)
            local_added += 1

        if local_added > 0:
            source_with_snippets_count += 1

    if not snippets:
        raise ValueError("No extracted snippets were found in Step 1 output.")

    return Step1SnippetCorpus(
        concept=concept,
        snippets=snippets,
        source_count=len(sources),
        source_with_snippets_count=source_with_snippets_count,
    )

