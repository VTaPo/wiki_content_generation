from __future__ import annotations

import json
import re
from typing import Any

_DANGLING_ABBREV_END_RE = re.compile(r"\b(?:i\.e|e\.g|etc)\.$", flags=re.IGNORECASE)


def parse_crawl4ai_extracted_content(raw_content: str | None) -> list[str]:
    """Parse Crawl4AI `extracted_content` JSON into snippet text blocks."""
    if not raw_content:
        return []

    return parse_llm_extracted_content(raw_content)


def parse_llm_extracted_content(raw_content: str | None) -> list[str]:
    """Parse JSON output from an extraction LLM call into snippet strings."""
    if not raw_content:
        return []
    data = _safe_json_parse(raw_content)
    snippets = _collect_snippets(data)
    return _dedupe_and_clean(snippets)


def _parse_snippets(raw_content: str) -> list[str]:
    """Backward-compatible parser for `{\"snippets\": [...]}` shaped payloads."""
    data = _safe_json_parse(raw_content)
    if not isinstance(data, dict):
        return []

    raw_snippets = data.get("snippets")
    if not isinstance(raw_snippets, list):
        raw_snippets = data.get("items")
    if not isinstance(raw_snippets, list):
        return []

    return _dedupe_and_clean([entry for entry in raw_snippets if isinstance(entry, str)])


def enforce_snippet_constraints(
    *,
    snippets: list[str],
    source_text: str,
    min_sentences: int,
    max_sentences: int,
) -> list[str]:
    """Keep snippets that are source-grounded and sentence-count bounded."""
    return _enforce_snippet_constraints(
        snippets=snippets,
        source_text=source_text,
        min_sentences=min_sentences,
        max_sentences=max_sentences,
    )


def _enforce_snippet_constraints(
    *,
    snippets: list[str],
    source_text: str,
    min_sentences: int,
    max_sentences: int,
) -> list[str]:
    if min_sentences < 1:
        min_sentences = 1
    if max_sentences < min_sentences:
        max_sentences = min_sentences

    source_normalized = _normalize_for_match(source_text)
    source_tokens = _tokenize_words(source_normalized)
    valid: list[str] = []
    seen: set[str] = set()

    for snippet in snippets:
        cleaned = " ".join(snippet.split())
        if not cleaned:
            continue

        sentence_list = _split_sentences(cleaned)
        sentence_list = _sanitize_complete_sentences(sentence_list)
        sentence_count = len(sentence_list)
        if sentence_count < min_sentences or sentence_count > max_sentences:
            continue

        rebuilt = " ".join(sentence_list)
        if not rebuilt:
            continue

        normalized_snippet = _normalize_for_match(rebuilt)
        if not _is_source_grounded(
            snippet_normalized=normalized_snippet,
            source_normalized=source_normalized,
            source_tokens=source_tokens,
        ):
            continue

        key = normalized_snippet.casefold()
        if key in seen:
            continue
        seen.add(key)
        valid.append(rebuilt)
    return valid


def _safe_json_parse(content: str) -> Any:
    candidates: list[str] = [content.strip()]

    block_match = re.search(r"<blocks>\s*([\s\S]*?)\s*</blocks>", content, flags=re.IGNORECASE)
    if block_match:
        candidates.insert(0, block_match.group(1).strip())

    for candidate in candidates:
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

        extracted = _extract_first_json_value(candidate)
        if extracted is not None:
            return extracted
    return {}


def _extract_first_json_value(text: str) -> Any | None:
    decoder = json.JSONDecoder()
    for idx, char in enumerate(text):
        if char not in "{[":
            continue
        try:
            value, _ = decoder.raw_decode(text[idx:])
            return value
        except json.JSONDecodeError:
            continue
    return None


def _split_sentences(text: str) -> list[str]:
    chunks = [chunk.strip() for chunk in re.split(r"(?<=[.!?])\s+", text.strip())]
    return [chunk for chunk in chunks if chunk]


def _is_complete_meaningful_sentence(sentence: str) -> bool:
    stripped = sentence.strip()
    if not stripped:
        return False
    if stripped.endswith("...") or stripped.endswith("…"):
        return False
    if not re.search(r"[.!?][\"')\]]*$", stripped):
        return False
    if _DANGLING_ABBREV_END_RE.search(stripped):
        return False
    if _has_unclosed_delimiters(stripped):
        return False
    word_count = len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", stripped))
    if word_count < 3:
        return False
    lowered = stripped.casefold()
    if lowered in _MEANINGLESS_SENTENCE_SET:
        return False
    return True


def _normalize_for_match(text: str) -> str:
    return " ".join(text.split()).casefold()


def _is_source_grounded(
    *,
    snippet_normalized: str,
    source_normalized: str,
    source_tokens: set[str],
) -> bool:
    if not source_normalized:
        return True
    if snippet_normalized in source_normalized:
        return True
    snippet_tokens = _tokenize_words(snippet_normalized)
    if len(snippet_tokens) < 3:
        return False
    overlap = sum(1 for token in snippet_tokens if token in source_tokens)
    return (overlap / len(snippet_tokens)) >= 0.75


def _tokenize_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9][a-z0-9'-]*", text.lower()))


def _has_unclosed_delimiters(text: str) -> bool:
    if text.count("(") > text.count(")"):
        return True
    if text.count("[") > text.count("]"):
        return True
    if text.count("{") > text.count("}"):
        return True
    return False


def _collect_snippets(node: Any) -> list[str]:
    out: list[str] = []
    if isinstance(node, str):
        out.append(node)
        return out

    if isinstance(node, list):
        for item in node:
            out.extend(_collect_snippets(item))
        return out

    if not isinstance(node, dict):
        return out

    if bool(node.get("error")):
        return out

    keys = ("snippets", "items", "blocks", "content")
    for key in keys:
        if key in node:
            out.extend(_collect_snippets(node.get(key)))
    return out


def _sanitize_complete_sentences(sentences: list[str]) -> list[str]:
    out: list[str] = []
    for sentence in sentences:
        text = sentence.strip()
        if not text:
            continue
        if not _is_complete_meaningful_sentence(text):
            continue
        out.append(text)
    return out


_MEANINGLESS_SENTENCE_SET = {
    "read more.",
    "learn more.",
    "click here.",
    "sign up.",
    "subscribe now.",
    "sign in.",
}


def _dedupe_and_clean(snippets: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for snippet in snippets:
        cleaned = " ".join(snippet.split())
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
    return out
