from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class Step1SnippetCorpus:
    """Flattened snippet corpus loaded from Step 1 output."""

    concept: str
    snippets: list[str]
    source_count: int
    source_with_snippets_count: int


@dataclass(slots=True, frozen=True)
class OutlineGenerationResult:
    """Serializable result payload for Step 2 outline generation."""

    concept: str
    outline_text: str
    headings: list[str]
    snippet_count: int
    generated_at: str
    used_snippet_count: int
    violations_after_generation: list[str]
    repaired: bool

    def to_dict(self) -> dict:
        return {
            "concept": self.concept,
            "generated_at": self.generated_at,
            "snippet_count": self.snippet_count,
            "used_snippet_count": self.used_snippet_count,
            "repaired": self.repaired,
            "violations_after_generation": self.violations_after_generation,
            "headings": self.headings,
            "outline_text": self.outline_text,
        }

