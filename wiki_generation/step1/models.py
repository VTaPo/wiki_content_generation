from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True, frozen=True)
class SearchResult:
    """Single URL candidate returned by OpenWeb Ninja search."""

    query: str
    url: str
    title: str | None = None
    snippet: str | None = None
    rank: int | None = None


@dataclass(slots=True, frozen=True)
class SearchHit:
    """Metadata recorded for a source URL from a specific query."""

    query: str
    title: str | None = None
    snippet: str | None = None
    rank: int | None = None


@dataclass(slots=True)
class SourceSnippets:
    """All Step-1 information tied to a URL."""

    url: str
    search_hits: list[SearchHit] = field(default_factory=list)
    extracted_snippets: list[str] = field(default_factory=list)
    fetch_ok: bool = False
    llm_ok: bool = False
    fetched_chars: int | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "url": self.url,
            "search_hits": [
                {
                    "query": hit.query,
                    "title": hit.title,
                    "snippet": hit.snippet,
                    "rank": hit.rank,
                }
                for hit in self.search_hits
            ],
            "extracted_snippets": self.extracted_snippets,
            "fetch_ok": self.fetch_ok,
            "llm_ok": self.llm_ok,
            "fetched_chars": self.fetched_chars,
            "error": self.error,
        }


@dataclass(slots=True)
class InitialSnippetsOutput:
    """Serializable output of Step 1."""

    concept: str
    generated_at: str
    queries: list[str]
    sources: list[SourceSnippets]

    def to_dict(self) -> dict:
        return {
            "concept": self.concept,
            "generated_at": self.generated_at,
            "queries": self.queries,
            "summary": {
                "source_count": len(self.sources),
                "source_with_snippets_count": sum(
                    1 for source in self.sources if source.extracted_snippets
                ),
            },
            "sources": [source.to_dict() for source in self.sources],
        }

