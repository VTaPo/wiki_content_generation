from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True, frozen=True)
class OutlineQuery:
    """Query derived from one heading in the outline."""

    id: str
    heading_level: int
    heading_title: str
    parent_heading: str | None
    query_text: str


@dataclass(slots=True)
class IndexedSnippetEntry:
    index: str
    text: str


@dataclass(slots=True)
class IndexedSourceEntry:
    index: str
    url: str
    origin: str
    snippets: list[IndexedSnippetEntry] = field(default_factory=list)


@dataclass(slots=True)
class FullSnippetsOutput:
    concept: str
    outline_path: str
    generated_at: str
    query_count: int
    step1_source_count: int
    step3_source_count: int
    source_count: int
    sources: list[IndexedSourceEntry]

    def to_dict(self) -> dict:
        return {
            "concept": self.concept,
            "outline_path": self.outline_path,
            "generated_at": self.generated_at,
            "summary": {
                "query_count": self.query_count,
                "step1_source_count": self.step1_source_count,
                "step3_source_count": self.step3_source_count,
                "source_count": self.source_count,
            },
            "sources": [
                {
                    "index": source.index,
                    "url": source.url,
                    "origin": source.origin,
                    "snippets": [
                        {"index": snippet.index, "text": snippet.text}
                        for snippet in source.snippets
                    ],
                }
                for source in self.sources
            ],
        }
