from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_SKIP_EXTENSIONS = (
    ".pdf",
    ".doc",
    ".docx",
    ".ppt",
    ".pptx",
    ".xls",
    ".xlsx",
    ".zip",
    ".rar",
    ".7z",
    ".tar",
    ".gz",
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".svg",
    ".webp",
    ".mp3",
    ".mp4",
    ".avi",
    ".mov",
)

_TRACKING_QUERY_KEYS = {
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "ref",
    "ref_src",
    "source",
}

_TRACKING_QUERY_PREFIXES = ("utm_",)


def normalize_url(url: str) -> str:
    """Return a stable URL for deduplication and crawling."""
    candidate = (url or "").strip()
    if not candidate:
        return ""

    if candidate.startswith("//"):
        candidate = f"https:{candidate}"

    parsed = urlsplit(candidate)
    if not parsed.scheme and parsed.path and "." in parsed.path:
        parsed = urlsplit(f"https://{candidate}")

    scheme = (parsed.scheme or "https").lower()
    if scheme not in {"http", "https"}:
        return ""

    netloc = parsed.netloc.lower().strip()
    if not netloc:
        return ""
    if scheme == "http" and netloc.endswith(":80"):
        netloc = netloc[:-3]
    if scheme == "https" and netloc.endswith(":443"):
        netloc = netloc[:-4]

    path = parsed.path or ""
    path = re.sub(r"/{2,}", "/", path)
    if path and path != "/" and path.endswith("/"):
        path = path[:-1]
    if path == "/":
        path = ""

    filtered_qs = []
    for key, value in parse_qsl(parsed.query, keep_blank_values=False):
        lowered = key.strip().lower()
        if not lowered:
            continue
        if lowered in _TRACKING_QUERY_KEYS:
            continue
        if any(lowered.startswith(prefix) for prefix in _TRACKING_QUERY_PREFIXES):
            continue
        filtered_qs.append((key, value))
    query = urlencode(filtered_qs, doseq=True)

    return urlunsplit((scheme, netloc, path, query, ""))


def should_skip_url(url: str) -> bool:
    """Return True for URLs unlikely to produce useful HTML snippet content."""
    normalized = normalize_url(url)
    if not normalized:
        return True

    parsed = urlsplit(normalized)
    if parsed.scheme not in {"http", "https"}:
        return True

    path = parsed.path.lower()
    if path.endswith(_SKIP_EXTENSIONS):
        return True
    if "/pdf/" in path:
        return True
    return False
