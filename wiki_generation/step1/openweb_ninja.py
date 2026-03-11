from __future__ import annotations

import asyncio
from collections.abc import Iterable
import logging

from aiolimiter import AsyncLimiter
import httpx

from .config import Step1Config
from .models import SearchResult

logger = logging.getLogger(__name__)


class OpenWebNinjaClient:
    """Wrapper for RapidAPI Real-Time Web Search (OpenWeb Ninja)."""

    def __init__(self, config: Step1Config):
        self._config = config
        self._client = httpx.AsyncClient(timeout=config.http_timeout_s)
        self._rate_limiter: AsyncLimiter | None = None
        if config.search_rate_limit_rps > 0:
            self._rate_limiter = AsyncLimiter(config.search_rate_limit_rps, 1.0)

    async def __aenter__(self) -> "OpenWebNinjaClient":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def search(self, query: str) -> list[SearchResult]:
        """Run one query and return normalized URL results."""
        params = {
            "q": query,
            "fetch_ai_overviews": str(self._config.search_fetch_ai_overviews).lower(),
            "num": self._config.search_num_results,
            "start": self._config.search_start,
            "gl": self._config.search_gl,
            "hl": self._config.search_hl,
            "nfpr": self._config.search_nfpr,
            "return_organic_result_video_thumbnail": str(
                self._config.search_return_video_thumbnail
            ).lower(),
            "deduplicate": str(self._config.search_deduplicate).lower(),
        }
        headers = {
            "x-rapidapi-key": self._config.rapidapi_key,
            "x-rapidapi-host": self._config.rapidapi_host,
        }

        endpoint = f"{self._config.openweb_base_url}{self._config.openweb_search_path}"
        attempts = max(1, self._config.search_retry_max_attempts)
        last_error: Exception | None = None
        logger.info(
            "[Step1/OpenWeb] Search request query=%r max_attempts=%d",
            query,
            attempts,
        )

        for attempt in range(1, attempts + 1):
            try:
                if self._rate_limiter is not None:
                    async with self._rate_limiter:
                        response = await self._client.get(
                            endpoint, params=params, headers=headers
                        )
                else:
                    response = await self._client.get(endpoint, params=params, headers=headers)
                if _should_retry_status(response.status_code) and attempt < attempts:
                    delay_s = _retry_delay_seconds(
                        attempt=attempt,
                        response=response,
                        base_delay_s=self._config.search_retry_base_delay_s,
                        backoff_factor=self._config.search_retry_backoff_factor,
                        max_delay_s=self._config.search_retry_max_delay_s,
                    )
                    logger.warning(
                        "OpenWeb search throttled/status=%s for query=%r (attempt %s/%s). "
                        "Retrying in %.2fs.",
                        response.status_code,
                        query,
                        attempt,
                        attempts,
                        delay_s,
                    )
                    await asyncio.sleep(delay_s)
                    continue

                response.raise_for_status()
                payload = response.json()
                results = self._parse_results(payload, query=query)
                logger.info(
                    "[Step1/OpenWeb] Search success query=%r attempt=%d results=%d",
                    query,
                    attempt,
                    len(results),
                )
                return results
            except httpx.HTTPStatusError as exc:
                last_error = exc
                if attempt < attempts and _should_retry_status(exc.response.status_code):
                    delay_s = _retry_delay_seconds(
                        attempt=attempt,
                        response=exc.response,
                        base_delay_s=self._config.search_retry_base_delay_s,
                        backoff_factor=self._config.search_retry_backoff_factor,
                        max_delay_s=self._config.search_retry_max_delay_s,
                    )
                    logger.warning(
                        "OpenWeb HTTP error status=%s for query=%r (attempt %s/%s). "
                        "Retrying in %.2fs.",
                        exc.response.status_code,
                        query,
                        attempt,
                        attempts,
                        delay_s,
                    )
                    await asyncio.sleep(delay_s)
                    continue
                raise
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_error = exc
                if attempt < attempts:
                    delay_s = _retry_delay_seconds(
                        attempt=attempt,
                        response=None,
                        base_delay_s=self._config.search_retry_base_delay_s,
                        backoff_factor=self._config.search_retry_backoff_factor,
                        max_delay_s=self._config.search_retry_max_delay_s,
                    )
                    logger.warning(
                        "OpenWeb network error for query=%r (attempt %s/%s): %s. "
                        "Retrying in %.2fs.",
                        query,
                        attempt,
                        attempts,
                        exc,
                        delay_s,
                    )
                    await asyncio.sleep(delay_s)
                    continue
                raise

        if last_error is not None:
            raise last_error
        return []

    @staticmethod
    def _parse_results(payload: object, *, query: str) -> list[SearchResult]:
        items = _locate_result_list(payload)
        results: list[SearchResult] = []

        for idx, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                continue
            url = _pick_url(item)
            if not url:
                continue

            title = _pick_first_str(item, ("title", "name"))
            snippet = _pick_first_str(item, ("snippet", "description", "content"))
            rank = item.get("position") or item.get("rank") or idx
            try:
                rank_int = int(rank) if rank is not None else None
            except (TypeError, ValueError):
                rank_int = idx

            results.append(
                SearchResult(
                    query=query,
                    url=url,
                    title=title,
                    snippet=snippet,
                    rank=rank_int,
                )
            )
        return results


def _locate_result_list(payload: object) -> list[object]:
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []

    direct_keys = ("data", "organic_results", "results", "items")
    for key in direct_keys:
        value = payload.get(key)
        if isinstance(value, list):
            return value

    data = payload.get("data")
    if isinstance(data, dict):
        for key in direct_keys:
            value = data.get(key)
            if isinstance(value, list):
                return value
    return []


def _pick_url(item: dict) -> str | None:
    keys = (
        "url",
        "link",
        "href",
        "source_url",
    )
    for key in keys:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    nested = item.get("source")
    if isinstance(nested, dict):
        for key in keys:
            value = nested.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def _pick_first_str(item: dict, keys: Iterable[str]) -> str | None:
    for key in keys:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _should_retry_status(status_code: int) -> bool:
    return status_code in {429, 500, 502, 503, 504}


def _retry_delay_seconds(
    *,
    attempt: int,
    response: httpx.Response | None,
    base_delay_s: float,
    backoff_factor: float,
    max_delay_s: float,
) -> float:
    if response is not None:
        retry_after = _parse_retry_after_seconds(response)
        if retry_after is not None:
            return min(max(0.0, retry_after), max_delay_s)

    delay = base_delay_s * (backoff_factor ** max(0, attempt - 1))
    return min(max(0.0, delay), max_delay_s)


def _parse_retry_after_seconds(response: httpx.Response) -> float | None:
    raw = response.headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return float(raw.strip())
    except ValueError:
        return None
