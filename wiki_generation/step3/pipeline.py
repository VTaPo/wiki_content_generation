from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from wiki_generation.step1.crawl4ai_client import Crawl4AiClient
from wiki_generation.step1.models import SearchHit, SourceSnippets
from wiki_generation.step1.openweb_ninja import OpenWebNinjaClient
from wiki_generation.step1.url_utils import normalize_url, should_skip_url

from .config import Step3Config
from .models import FullSnippetsOutput, IndexedSnippetEntry, IndexedSourceEntry, OutlineQuery
from .outline_query_builder import build_outline_queries
from .step1_context import load_step1_context


async def run_full_snippet_collection(
    *,
    outline_path: str | Path,
    step1_output_path: str | Path,
    config: Step3Config | None = None,
) -> FullSnippetsOutput:
    """Collect full snippets by querying each outline heading/subheading."""
    cfg = config or Step3Config.from_yaml()
    step1_context = load_step1_context(step1_output_path)
    outline_text = Path(outline_path).read_text(encoding="utf-8")

    queries = build_outline_queries(
        outline_text,
        concept=step1_context.concept,
        use_concept_prefix=cfg.use_concept_prefix,
        include_parent_for_subsection_query=cfg.include_parent_for_subsection_query,
        max_queries=cfg.max_queries,
    )
    if not queries:
        raise ValueError("No valid heading queries could be extracted from outline.")

    source_by_url = await _search_sources(
        queries=queries,
        runtime_config=cfg.runtime,
        excluded_urls=step1_context.urls if cfg.exclude_step1_urls else set(),
        search_concurrency=cfg.search_concurrency,
    )
    sources = list(source_by_url.values())
    if cfg.max_sources_to_crawl > 0 and len(sources) > cfg.max_sources_to_crawl:
        sources = _select_top_sources_for_crawl(
            sources=sources,
            limit=cfg.max_sources_to_crawl,
        )

    if sources:
        await _extract_source_snippets(
            sources=sources,
            runtime_config=cfg.runtime,
            query_focused_extraction=cfg.query_focused_extraction,
            max_query_focuses_per_url=cfg.max_query_focuses_per_url,
            fallback_concept=step1_context.concept,
        )

    if cfg.drop_sources_without_snippets:
        sources = [source for source in sources if source.extracted_snippets]

    step1_sources = _load_step1_sources(step1_output_path)
    if cfg.drop_sources_without_snippets:
        step1_sources = [source for source in step1_sources if source.extracted_snippets]

    combined = _combine_step_sources(step1_sources=step1_sources, step3_sources=sources)
    indexed_sources = _to_indexed_sources(combined)
    step1_count = sum(1 for _, origin in combined if origin in {"step1", "step1+step3"})
    step3_count = sum(1 for _, origin in combined if origin in {"step3", "step1+step3"})

    return FullSnippetsOutput(
        concept=step1_context.concept,
        outline_path=str(Path(outline_path)),
        generated_at=datetime.now(timezone.utc).isoformat(),
        query_count=len(queries),
        step1_source_count=step1_count,
        step3_source_count=step3_count,
        source_count=len(indexed_sources),
        sources=indexed_sources,
    )


def write_full_snippets_json(output: FullSnippetsOutput, destination: str | Path) -> Path:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(output.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


async def _search_sources(
    *,
    queries: list[OutlineQuery],
    runtime_config,
    excluded_urls: set[str],
    search_concurrency: int,
) -> dict[str, SourceSnippets]:
    source_by_url: dict[str, SourceSnippets] = {}
    async with OpenWebNinjaClient(runtime_config) as search_client:
        semaphore = asyncio.Semaphore(max(1, search_concurrency))
        search_results = await asyncio.gather(
            *[
                _search_one_query(
                    search_client=search_client,
                    query=query,
                    semaphore=semaphore,
                )
                for query in queries
            ]
        )
        for query, query_results in search_results:
            for result in query_results:
                normalized_url = normalize_url(result.url)
                if should_skip_url(normalized_url):
                    continue
                if normalized_url in excluded_urls:
                    continue
                source = source_by_url.get(normalized_url)
                if source is None:
                    source = SourceSnippets(url=normalized_url)
                    source_by_url[normalized_url] = source
                source.search_hits.append(
                    SearchHit(
                        query=result.query,
                        title=result.title,
                        snippet=result.snippet,
                        rank=result.rank,
                    )
                )
    return source_by_url


async def _extract_source_snippets(
    *,
    sources: list[SourceSnippets],
    runtime_config,
    query_focused_extraction: bool,
    max_query_focuses_per_url: int,
    fallback_concept: str,
) -> None:
    crawl_client = Crawl4AiClient(runtime_config)
    fetch_semaphore = asyncio.Semaphore(runtime_config.crawl_concurrency)

    async with crawl_client.create_crawler() as crawler:
        await asyncio.gather(
            *[
                _enrich_source(
                    source=source,
                    crawl_client=crawl_client,
                    crawler=crawler,
                    fetch_semaphore=fetch_semaphore,
                    query_focused_extraction=query_focused_extraction,
                    max_query_focuses_per_url=max_query_focuses_per_url,
                    fallback_concept=fallback_concept,
                )
                for source in sources
            ]
        )


async def _enrich_source(
    *,
    source: SourceSnippets,
    crawl_client: Crawl4AiClient,
    crawler,
    fetch_semaphore: asyncio.Semaphore,
    query_focused_extraction: bool,
    max_query_focuses_per_url: int,
    fallback_concept: str,
) -> None:
    query_focuses = _unique_hit_queries(source)
    if not query_focuses:
        query_focuses = [fallback_concept]
    if not query_focused_extraction:
        query_focuses = [fallback_concept]
    else:
        query_focuses = query_focuses[: max(1, max_query_focuses_per_url)]

    all_snippets: list[str] = []
    seen: set[str] = set()
    errors: list[str] = []
    fetch_ok_any = False
    extract_ok_any = False
    fetched_chars_max: int | None = None
    cached_markdown: str | None = None

    for idx, focus in enumerate(query_focuses):
        result = await crawl_client.extract_snippets(
            crawler,
            url=source.url,
            concept=focus,
            fetch_semaphore=fetch_semaphore,
            prefetched_markdown=cached_markdown,
            prefetched_chars=fetched_chars_max,
        )

        if idx == 0 and result.page_markdown:
            cached_markdown = result.page_markdown

        fetch_ok_any = fetch_ok_any or result.fetch_ok
        extract_ok_any = extract_ok_any or result.extraction_ok
        if result.fetched_chars is not None:
            fetched_chars_max = (
                result.fetched_chars
                if fetched_chars_max is None
                else max(fetched_chars_max, result.fetched_chars)
            )
        if result.error:
            errors.append(f"[{focus}] {result.error}")

        for snippet in result.snippets:
            key = snippet.casefold()
            if key in seen:
                continue
            seen.add(key)
            all_snippets.append(snippet)

        # No need to retry fetching the same URL for other focus strings.
        if idx == 0 and not result.fetch_ok:
            break

    source.fetch_ok = fetch_ok_any
    source.llm_ok = extract_ok_any
    source.fetched_chars = fetched_chars_max
    source.extracted_snippets = all_snippets
    source.error = "; ".join(errors) if errors else None


def _to_indexed_sources(
    sources: list[tuple[SourceSnippets, str]]
) -> list[IndexedSourceEntry]:
    indexed_sources: list[IndexedSourceEntry] = []
    for i, (source, origin) in enumerate(sources, start=1):
        snippets = [
            IndexedSnippetEntry(index=f"{i}.{j}", text=snippet)
            for j, snippet in enumerate(source.extracted_snippets, start=1)
        ]
        indexed_sources.append(
            IndexedSourceEntry(
                index=str(i),
                url=source.url,
                origin=origin,
                snippets=snippets,
            )
        )
    return indexed_sources


def _select_top_sources_for_crawl(
    *,
    sources: list[SourceSnippets],
    limit: int,
) -> list[SourceSnippets]:
    if limit < 1:
        return []
    ordered = sorted(sources, key=_source_priority_key)
    return ordered[:limit]


def _source_priority_key(source: SourceSnippets) -> tuple[int, int, int, str]:
    query_count = len(
        {
            (hit.query or "").strip().casefold()
            for hit in source.search_hits
            if (hit.query or "").strip()
        }
    )
    hit_count = len(source.search_hits)
    best_rank = min(
        (
            hit.rank
            for hit in source.search_hits
            if isinstance(hit.rank, int) and hit.rank > 0
        ),
        default=10_000,
    )
    return (-query_count, -hit_count, best_rank, source.url)


def _unique_hit_queries(source: SourceSnippets) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for hit in source.search_hits:
        query = (hit.query or "").strip()
        if not query:
            continue
        key = query.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(query)
    return out


async def _search_one_query(
    *,
    search_client: OpenWebNinjaClient,
    query: OutlineQuery,
    semaphore: asyncio.Semaphore,
) -> tuple[OutlineQuery, list]:
    try:
        async with semaphore:
            results = await search_client.search(query.query_text)
    except Exception:
        results = []
    return query, results


def _load_step1_sources(path: str | Path) -> list[SourceSnippets]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return []
    raw_sources = payload.get("sources")
    if not isinstance(raw_sources, list):
        return []

    sources: list[SourceSnippets] = []
    for item in raw_sources:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        if not isinstance(url, str) or not url.strip():
            continue
        normalized_url = normalize_url(url)
        if should_skip_url(normalized_url):
            continue
        raw_snippets = item.get("extracted_snippets")
        snippets: list[str] = []
        if isinstance(raw_snippets, list):
            for raw in raw_snippets:
                if isinstance(raw, str) and raw.strip():
                    snippets.append(" ".join(raw.split()))
        source = SourceSnippets(
            url=normalized_url,
            extracted_snippets=snippets,
            fetch_ok=bool(item.get("fetch_ok", False)),
            llm_ok=bool(item.get("llm_ok", False)),
            fetched_chars=item.get("fetched_chars"),
            error=item.get("error"),
        )
        sources.append(source)
    return sources


def _combine_step_sources(
    *,
    step1_sources: list[SourceSnippets],
    step3_sources: list[SourceSnippets],
) -> list[tuple[SourceSnippets, str]]:
    combined_map: dict[str, tuple[SourceSnippets, str]] = {}
    ordered_urls: list[str] = []

    def add_source(source: SourceSnippets, origin: str) -> None:
        existing = combined_map.get(source.url)
        if existing is None:
            copy = SourceSnippets(
                url=source.url,
                search_hits=list(source.search_hits),
                extracted_snippets=list(source.extracted_snippets),
                fetch_ok=source.fetch_ok,
                llm_ok=source.llm_ok,
                fetched_chars=source.fetched_chars,
                error=source.error,
            )
            combined_map[source.url] = (copy, origin)
            ordered_urls.append(source.url)
            return

        existing_source, existing_origin = existing
        merged_origin = (
            existing_origin
            if existing_origin == origin
            else "step1+step3"
        )

        seen = {snippet.casefold() for snippet in existing_source.extracted_snippets}
        for snippet in source.extracted_snippets:
            key = snippet.casefold()
            if key in seen:
                continue
            seen.add(key)
            existing_source.extracted_snippets.append(snippet)

        existing_source.fetch_ok = existing_source.fetch_ok or source.fetch_ok
        existing_source.llm_ok = existing_source.llm_ok or source.llm_ok
        if source.fetched_chars is not None:
            if existing_source.fetched_chars is None:
                existing_source.fetched_chars = source.fetched_chars
            else:
                existing_source.fetched_chars = max(
                    existing_source.fetched_chars, source.fetched_chars
                )
        if source.error:
            if existing_source.error:
                existing_source.error = f"{existing_source.error}; {source.error}"
            else:
                existing_source.error = source.error
        existing_source.search_hits.extend(source.search_hits)
        combined_map[source.url] = (existing_source, merged_origin)

    for source in step1_sources:
        add_source(source, "step1")
    for source in step3_sources:
        add_source(source, "step3")

    return [combined_map[url] for url in ordered_urls]
