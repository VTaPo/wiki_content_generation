from __future__ import annotations

import re

from .models import OutlineQuery


HEADING_RE = re.compile(r"^(#{1,2})\s+(.+?)\s*$")


def build_outline_queries(
    outline_text: str,
    *,
    concept: str,
    use_concept_prefix: bool,
    include_parent_for_subsection_query: bool,
    max_queries: int,
) -> list[OutlineQuery]:
    """Build ordered query list from outline heading lines."""
    lines = [line.strip() for line in outline_text.splitlines() if line.strip()]
    queries: list[OutlineQuery] = []
    seen_queries: set[str] = set()
    current_level1_title: str | None = None

    for line in lines:
        if len(queries) >= max_queries:
            break

        match = HEADING_RE.match(line)
        if not match:
            continue

        level = len(match.group(1))
        title = " ".join(match.group(2).split())
        if not title:
            continue

        if level == 1:
            current_level1_title = title
            query_text = _build_query_text(
                concept=concept,
                heading=title,
                parent=None,
                use_concept_prefix=use_concept_prefix,
                include_parent_for_subsection_query=include_parent_for_subsection_query,
            )
            parent = None
        else:
            parent = current_level1_title
            query_text = _build_query_text(
                concept=concept,
                heading=title,
                parent=parent,
                use_concept_prefix=use_concept_prefix,
                include_parent_for_subsection_query=include_parent_for_subsection_query,
            )

        query_key = query_text.casefold()
        if query_key in seen_queries:
            continue
        seen_queries.add(query_key)

        queries.append(
            OutlineQuery(
                id=f"Q{len(queries) + 1:03d}",
                heading_level=level,
                heading_title=title,
                parent_heading=parent,
                query_text=query_text,
            )
        )

    return queries


def _build_query_text(
    *,
    concept: str,
    heading: str,
    parent: str | None,
    use_concept_prefix: bool,
    include_parent_for_subsection_query: bool,
) -> str:
    parts: list[str] = []
    if use_concept_prefix:
        parts.append(concept.strip())

    if parent and include_parent_for_subsection_query:
        parts.append(parent.strip())
    parts.append(heading.strip())

    return " ".join(part for part in parts if part).strip()

