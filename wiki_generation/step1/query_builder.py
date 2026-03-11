from __future__ import annotations


QUERY_PATTERNS: tuple[str, str, str] = (
    "{concept} definition essence",
    "{concept} history types",
    "{concept} applications advancements limitations",
)


def build_guided_queries(concept: str) -> list[str]:
    """Build the fixed broad-but-guided query set for a concept."""
    clean_concept = concept.strip()
    if not clean_concept:
        raise ValueError("Concept must be a non-empty string.")
    return [pattern.format(concept=clean_concept) for pattern in QUERY_PATTERNS]

