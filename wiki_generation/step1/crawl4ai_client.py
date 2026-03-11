from __future__ import annotations

import asyncio
import html as html_lib
import logging
import re
from dataclasses import dataclass
from typing import Any

from crawl4ai.async_configs import BrowserConfig
from crawl4ai.async_webcrawler import AsyncWebCrawler, CrawlerRunConfig
from openai import AsyncOpenAI

from .config import Step1Config
from .snippet_extractor import (
    parse_llm_extracted_content,
)

logger = logging.getLogger(__name__)

# Guardrail cap for content sent to the extraction model.
LLM_MAX_CHARS: int = 25_000

_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_LIST_RE = re.compile(r"^[-*+]\s+|^\d+[.)]\s+")
_MULTI_LINK_RE = re.compile(r"\[[^\]]+\]\([^)]+\).*\[[^\]]+\]\([^)]+\)")


@dataclass(slots=True, frozen=True)
class CrawlExtractionResult:
    snippets: list[str]
    fetched_chars: int | None
    fetch_ok: bool
    extraction_ok: bool
    error: str | None = None
    page_markdown: str | None = None


class Crawl4AiClient:
    """Crawl4AI wrapper with split fetch/extraction phases for reliability."""

    def __init__(self, config: Step1Config):
        self._config = config
        self._openai_client = AsyncOpenAI(api_key=config.openai_api_key)

    def create_browser_config(self) -> BrowserConfig:
        return BrowserConfig(
            user_agent=self._config.user_agent,
            headless=True,
        )

    def create_crawler(self) -> AsyncWebCrawler:
        return AsyncWebCrawler(config=self.create_browser_config())

    async def extract_snippets(
        self,
        crawler: AsyncWebCrawler,
        *,
        url: str,
        concept: str,
        fetch_semaphore: asyncio.Semaphore | None = None,
        prefetched_markdown: str | None = None,
        prefetched_chars: int | None = None,
    ) -> CrawlExtractionResult:
        """Fetch URL and extract concept snippets with separate phase timeouts."""
        logger.info("[Step1/Crawl4AI] Begin URL=%s concept=%s", url, concept)

        if prefetched_markdown is not None:
            markdown = prefetched_markdown
            fetched_chars = prefetched_chars if prefetched_chars is not None else len(markdown)
            logger.info(
                "[Step1/Crawl4AI] Reusing prefetched content URL=%s fetched_chars=%d",
                url,
                fetched_chars,
            )
        else:
            timeout_s = self._config.crawl_timeout_s
            max_attempts = 1 + max(0, self._config.crawl_retry_max)
            markdown: str | None = None

            for attempt in range(1, max_attempts + 1):
                try:
                    if fetch_semaphore is None:
                        markdown = await self._fetch_page_markdown(
                            crawler,
                            url=url,
                            timeout_s=timeout_s,
                        )
                    else:
                        # Fetch concurrency is limited, but LLM extraction runs
                        # outside this semaphore for better throughput.
                        async with fetch_semaphore:
                            markdown = await self._fetch_page_markdown(
                                crawler,
                                url=url,
                                timeout_s=timeout_s,
                            )
                    break
                except asyncio.TimeoutError:
                    if attempt < max_attempts:
                        new_timeout = timeout_s * 2
                        logger.warning(
                            "[Step1/Crawl4AI] Fetch timeout URL=%s attempt=%d/%d timeout=%ds; retrying with %ds",
                            url,
                            attempt,
                            max_attempts,
                            timeout_s,
                            new_timeout,
                        )
                        timeout_s = new_timeout
                        continue
                    logger.warning(
                        "[Step1/Crawl4AI] Timeout URL=%s after %d attempts",
                        url,
                        max_attempts,
                    )
                    return CrawlExtractionResult(
                        snippets=[],
                        fetched_chars=None,
                        fetch_ok=False,
                        extraction_ok=False,
                        error=f"Crawl/Extraction timeout after {timeout_s + self._config.crawl_timeout_buffer_s}s",
                        page_markdown=None,
                    )
                except Exception as exc:  # pragma: no cover - runtime integration path
                    logger.warning("[Step1/Crawl4AI] Runtime failure URL=%s error=%s", url, exc)
                    return CrawlExtractionResult(
                        snippets=[],
                        fetched_chars=None,
                        fetch_ok=False,
                        extraction_ok=False,
                        error=f"Crawl/Extraction failure: {exc}",
                        page_markdown=None,
                    )

            if not markdown:
                logger.warning("[Step1/Crawl4AI] Empty page text URL=%s", url)
                return CrawlExtractionResult(
                    snippets=[],
                    fetched_chars=None,
                    fetch_ok=False,
                    extraction_ok=False,
                    error="Empty page content after fetch.",
                    page_markdown=None,
                )

            fetched_chars = len(markdown)
            logger.info(
                "[Step1/Crawl4AI] Navigation success URL=%s fetched_chars=%d",
                url,
                fetched_chars,
            )

        if fetched_chars < max(1, self._config.llm_min_content_chars):
            logger.info(
                "[Step1/Crawl4AI] Skip LLM extraction URL=%s fetched_chars=%d min_content_chars=%d",
                url,
                fetched_chars,
                self._config.llm_min_content_chars,
            )
            return CrawlExtractionResult(
                snippets=[],
                fetched_chars=fetched_chars,
                fetch_ok=True,
                extraction_ok=False,
                error=(
                    f"Insufficient extracted content for reliable snippet extraction "
                    f"({fetched_chars} < {self._config.llm_min_content_chars} chars)."
                ),
                page_markdown=markdown,
            )

        parsed_snippets = await self._extract_with_llm(markdown, concept=concept, url=url)
        logger.info(
            "[Step1/Crawl4AI] Raw extracted snippets URL=%s count=%d",
            url,
            len(parsed_snippets),
        )

        snippets = parsed_snippets

        logger.info(
            "[Step1/Crawl4AI] Extracted snippets URL=%s count=%d",
            url,
            len(snippets),
        )

        if not snippets:
            logger.warning(
                "[Step1/Crawl4AI] No snippets URL=%s (parsed=%d, fetched_chars=%d)",
                url,
                len(parsed_snippets),
                fetched_chars,
            )
            return CrawlExtractionResult(
                snippets=[],
                fetched_chars=fetched_chars,
                fetch_ok=True,
                extraction_ok=False,
                error="LLM extraction returned no snippets.",
                page_markdown=markdown,
            )

        return CrawlExtractionResult(
            snippets=snippets,
            fetched_chars=fetched_chars,
            fetch_ok=True,
            extraction_ok=True,
            error=None,
            page_markdown=markdown,
        )

    async def _fetch_page_markdown(
        self,
        crawler: AsyncWebCrawler,
        *,
        url: str,
        timeout_s: int,
    ) -> str | None:
        run_config = CrawlerRunConfig(
            user_agent=self._config.user_agent,
            page_timeout=timeout_s * 1000,
            delay_before_return_html=self._config.crawl_delay_before_return_html_s,
            excluded_tags=list(self._config.preprocess_excluded_tags),
            excluded_selector=self._config.preprocess_excluded_selector,
            remove_overlay_elements=self._config.preprocess_remove_overlay_elements,
        )

        hard_timeout = timeout_s + self._config.crawl_timeout_buffer_s
        container = await asyncio.wait_for(crawler.arun(url, config=run_config), timeout=hard_timeout)

        if not container:
            logger.warning("[Step1/Crawl4AI] Empty crawler container URL=%s", url)
            return None

        first = _first_result(container)
        if first is None:
            logger.warning("[Step1/Crawl4AI] Invalid crawl result URL=%s", url)
            return None
        if not getattr(first, "success", False):
            status = getattr(first, "status_code", None)
            logger.warning("[Step1/Crawl4AI] Navigation failed URL=%s status=%s", url, status)
            return None

        markdown = _get_markdown_text(first)
        if markdown:
            return markdown

        # Fallback for pages where markdown generation is empty.
        text = _extract_source_text(first)
        return text or None

    async def _extract_with_llm(
        self,
        markdown: str,
        *,
        concept: str,
        url: str,
    ) -> list[str]:
        content = _compress_markdown_for_extraction(markdown, LLM_MAX_CHARS)
        model = _resolve_openai_model(self._config.llm_model)
        token_kwarg = _max_tokens_kwarg(model, self._config.llm_max_completion_tokens)
        instruction = _build_instruction(
            concept=concept,
            min_sentences=self._config.snippet_min_sentences,
            max_sentences=self._config.snippet_max_sentences,
        )

        try:
            request_kwargs: dict[str, Any] = {
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a strict extraction assistant. "
                            "Extract only evidence that appears in the given page content. "
                            "Do not add external knowledge. Return only JSON."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"{instruction}\n\n"
                            "Return JSON object: {\"snippets\": [\"...\"]}.\n"
                            "Do not include references, footers, nav text, cookie banners, or boilerplate.\n\n"
                            f"Page content:\n{content}"
                        ),
                    },
                ],
                "response_format": {"type": "json_object"},
                **token_kwarg,
            }
            if _supports_custom_temperature(model):
                request_kwargs["temperature"] = self._config.llm_temperature
            elif abs(float(self._config.llm_temperature) - 1.0) > 1e-9:
                logger.debug(
                    "[Step1/Crawl4AI] Ignoring llm.temperature=%s for model=%s (fixed default only).",
                    self._config.llm_temperature,
                    model,
                )
            response = await asyncio.wait_for(
                self._openai_client.chat.completions.create(**request_kwargs),
                timeout=self._config.llm_timeout_s,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "[Step1/Crawl4AI] LLM timeout URL=%s model=%s after %ss",
                url,
                model,
                self._config.llm_timeout_s,
            )
            return []
        except Exception as exc:  # pragma: no cover - runtime integration path
            logger.warning(
                "[Step1/Crawl4AI] LLM extraction failed URL=%s model=%s error=%s",
                url,
                model,
                exc,
            )
            return []

        raw = response.choices[0].message.content or ""
        return parse_llm_extracted_content(raw)


def _build_instruction(
    *,
    concept: str,
    min_sentences: int,
    max_sentences: int,
) -> str:
    # prompt = (
    #     f"Task: extract snippets from the page content that are explicitly about '{concept}'.\n"
    #     "Hard rules:\n"
    #     "1) Preserve original wording from the page; do not paraphrase and do not add external knowledge.\n"
    #     f"2) Each snippet must contain at least {min_sentences} and at most {max_sentences} complete sentence(s).\n"
    #     "3) Snippet length is only a condition. Prioritize meaningful snippets that contain valuable knowledge about the concept.\n"
    #     "4) If a sentence is too general or only introductory without meaningful information, extend the snippet using immediately following relevant sentences.\n"
    #     "5) Every snippet must be self-contained and fully finished.\n"
    #     "6) Never output truncated text, cut-off fragments, dangling clauses, teaser lines, unfinished endings, or snippets ending with ellipses (...).\n"
    #     "7) Ignore landing/hero sections, headers, footers, menus/navigation, sidebars, references, cookie banners, and boilerplate."
    # )
    prompt = (
        f"Task: extract snippets from the page content that are explicitly about '{concept}'.\n"
        "Hard rules:\n"
        "1) Preserve original wording from the page; do not paraphrase and do not add external knowledge.\n"
        f"2) Each snippet can contain a maximum of {max_sentences} complete sentences.\n"
        "3) Snippet length is only a condition. Prioritize meaningful snippets that contain valuable knowledge about the concept.\n"
        "4) If a sentence is too general or only introductory without meaningful information, extend the snippet using immediately following relevant sentences.\n"
        "5) Every snippet must be self-contained and fully finished.\n"
        "6) Never output truncated text, cut-off fragments, dangling clauses, teaser lines, unfinished endings, or snippets ending with ellipses (...).\n"
        "7) Ignore landing/hero sections, headers, footers, menus/navigation, sidebars, references, cookie banners, and boilerplate."
    )
    return prompt


def _resolve_openai_model(model: str) -> str:
    clean = (model or "").strip()
    if not clean:
        return "gpt-5-mini"
    if "/" in clean:
        return clean.split("/", 1)[1]
    return clean


def _max_tokens_kwarg(model: str, n: int) -> dict:
    bare = model.split("/")[-1].lower()
    if bare.startswith(("o1", "o2", "o3", "o4", "gpt-5")):
        return {"max_completion_tokens": n}
    return {"max_tokens": n}


def _supports_custom_temperature(model: str) -> bool:
    bare = model.split("/")[-1].lower()
    return not bare.startswith(("o1", "o2", "o3", "o4", "gpt-5"))


def _first_result(container: Any) -> Any:
    if hasattr(container, "__iter__") and not isinstance(container, (str, bytes, dict)):
        return next(iter(container), None)
    return container


def _get_markdown_text(result: Any) -> str:
    markdown = getattr(result, "markdown", None)
    if markdown is None:
        return ""
    if isinstance(markdown, str):
        return markdown.strip()

    for attr in ("raw_markdown", "fit_markdown", "markdown_with_citations"):
        value = getattr(markdown, attr, None)
        if isinstance(value, str) and value.strip():
            return value.strip()

    if isinstance(markdown, dict):
        for key in ("raw_markdown", "fit_markdown"):
            value = markdown.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

    return str(markdown).strip()


def _extract_source_text(result: Any) -> str:
    cleaned_html = getattr(result, "cleaned_html", None)
    if isinstance(cleaned_html, str) and cleaned_html.strip():
        return _html_to_text(cleaned_html)

    markdown_text = _get_markdown_text(result)
    if markdown_text:
        return " ".join(markdown_text.split())

    raw_html = getattr(result, "html", None)
    if isinstance(raw_html, str) and raw_html.strip():
        return _html_to_text(raw_html)
    return ""


def _html_to_text(html: str) -> str:
    stripped = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", html)
    stripped = re.sub(r"(?is)<[^>]+>", " ", stripped)
    stripped = html_lib.unescape(stripped)
    return " ".join(stripped.split())


def _compress_markdown_for_extraction(markdown: str, max_chars: int) -> str:
    markdown = "\n".join(
        line for line in markdown.splitlines() if not _MULTI_LINK_RE.search(line)
    )

    if len(markdown) <= max_chars:
        return markdown

    kept: list[str] = []
    for line in markdown.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            kept.append(s)
        elif _LIST_RE.match(s):
            kept.append(_LINK_RE.sub(r"\1", s))
        elif s.startswith("|"):
            kept.append(_LINK_RE.sub(r"\1", s))
        elif re.match(r"^\[.+?\]\(.+?\)\s*$", s):
            kept.append(_LINK_RE.sub(r"\1", s))

    compressed = "\n".join(kept)
    if len(compressed) >= 150:
        return compressed[:max_chars]
    return markdown[:max_chars]
