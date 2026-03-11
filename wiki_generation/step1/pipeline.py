from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import httpx

from .config import Step1Config
from .crawl4ai_client import Crawl4AiClient
from .models import InitialSnippetsOutput, SearchHit, SourceSnippets
from .openweb_ninja import OpenWebNinjaClient
from .query_builder import build_guided_queries
from .url_utils import normalize_url, should_skip_url

logger = logging.getLogger(__name__)


async def run_initial_snippets(
    concept: str, config: Step1Config | None = None
) -> InitialSnippetsOutput:
    """Execute Step 1 and return normalized output data."""
    clean_concept = concept.strip()
    if not clean_concept:
        raise ValueError("Concept must be non-empty.")

    cfg = config or Step1Config.from_yaml()
    queries = build_guided_queries(clean_concept)
    logger.info("[Step1] Concept: %s", clean_concept)
    logger.info("[Step1] Guided queries (%d): %s", len(queries), queries)
    sources = await _collect_sources(clean_concept, queries, cfg)
    source_with_snippets = sum(1 for source in sources if source.extracted_snippets)
    total_snippets = sum(len(source.extracted_snippets) for source in sources)
    logger.info(
        "[Step1] Completed. sources=%d, sources_with_snippets=%d, total_snippets=%d",
        len(sources),
        source_with_snippets,
        total_snippets,
    )

    return InitialSnippetsOutput(
        concept=clean_concept,
        generated_at=datetime.now(timezone.utc).isoformat(),
        queries=queries,
        sources=sources,
    )


def write_initial_snippets_json(
    output: InitialSnippetsOutput, destination: str | Path
) -> Path:
    """Write the step-1 output JSON to disk."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(output.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


async def _collect_sources(
    concept: str, queries: list[str], cfg: Step1Config
) -> list[SourceSnippets]:
    source_by_url: dict[str, SourceSnippets] = {}
    logger.info(
        "[Step1] Search stage started. query_count=%d, search_concurrency=%d",
        len(queries),
        max(1, cfg.search_concurrency),
    )

    async with OpenWebNinjaClient(cfg) as search_client:
        search_semaphore = asyncio.Semaphore(max(1, cfg.search_concurrency))
        query_results_list = await asyncio.gather(
            *[
                _search_one_query(
                    search_client=search_client,
                    query=query,
                    semaphore=search_semaphore,
                )
                for query in queries
            ]
        )
        for query, query_results in zip(queries, query_results_list):
            logger.info(
                "[Step1] Search query done. query=%r, results=%d",
                query,
                len(query_results),
            )
            for result in query_results:
                normalized_url = normalize_url(result.url)
                if should_skip_url(normalized_url):
                    logger.debug("[Step1] Skip URL=%s", result.url)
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

    sources = list(source_by_url.values())
    if not sources:
        logger.warning("[Step1] Search stage returned zero URLs.")
        return sources

    logger.info("[Step1] Search stage completed. unique_urls=%d", len(sources))
    crawl_client = Crawl4AiClient(cfg)
    fetch_semaphore = asyncio.Semaphore(cfg.crawl_concurrency)
    logger.info(
        "[Step1] Crawl+extract stage started. url_count=%d, crawl_concurrency=%d",
        len(sources),
        max(1, cfg.crawl_concurrency),
    )

    async with crawl_client.create_crawler() as crawler:
        await asyncio.gather(
            *[
                _enrich_source(
                    concept=concept,
                    source=source,
                    crawl_client=crawl_client,
                    crawler=crawler,
                    fetch_semaphore=fetch_semaphore,
                )
                for source in sources
            ]
        )

    sources.sort(key=lambda item: item.url)
    ok_fetch = sum(1 for source in sources if source.fetch_ok)
    ok_extract = sum(1 for source in sources if source.llm_ok)
    logger.info(
        "[Step1] Crawl+extract stage completed. fetch_ok=%d/%d, extract_ok=%d/%d",
        ok_fetch,
        len(sources),
        ok_extract,
        len(sources),
    )
    return sources


async def _enrich_source(
    *,
    concept: str,
    source: SourceSnippets,
    crawl_client: Crawl4AiClient,
    crawler,
    fetch_semaphore: asyncio.Semaphore,
) -> None:
    logger.info("[Step1] Extract start. url=%s", source.url)
    result = await crawl_client.extract_snippets(
        crawler,
        url=source.url,
        concept=concept,
        fetch_semaphore=fetch_semaphore,
    )
    source.fetch_ok = result.fetch_ok
    source.llm_ok = result.extraction_ok
    source.fetched_chars = result.fetched_chars
    source.extracted_snippets = result.snippets
    source.error = result.error
    logger.info(
        "[Step1] Extract done. url=%s fetch_ok=%s llm_ok=%s snippets=%d fetched_chars=%s error=%s",
        source.url,
        source.fetch_ok,
        source.llm_ok,
        len(source.extracted_snippets),
        source.fetched_chars,
        source.error,
    )


async def _search_one_query(
    *,
    search_client: OpenWebNinjaClient,
    query: str,
    semaphore: asyncio.Semaphore,
):
    logger.info("[Step1] Search query start. query=%r", query)
    async with semaphore:
        try:
            return await search_client.search(query)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status not in {429, 500, 502, 503, 504}:
                raise
            logger.warning(
                "Step1 search exhausted retries for query=%r with status=%s; skipping query.",
                query,
                status,
            )
            return []
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            logger.warning("Step1 search failed for query=%r: %s", query, exc)
            return []
