from __future__ import annotations

import re
from dataclasses import dataclass


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(slots=True)
class HeadingEntry:
    level: int
    title: str
    summary: str | None = None


@dataclass(slots=True)
class OutlineSection:
    title: str
    summary: str | None = None
    subsections: list[HeadingEntry] | None = None


def normalize_outline_text(raw_text: str) -> str:
    """Normalize model output into heading lines + optional concise summary lines."""
    lines_out: list[str] = []
    active_heading_seen = False
    summary_added_for_active = False
    last_heading_key: str | None = None

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        heading_match = HEADING_RE.match(line)
        if heading_match:
            level = len(heading_match.group(1))
            title = _normalize_title(heading_match.group(2))
            if not title:
                continue
            normalized_heading = f"{'#' * level} {title}"
            heading_key = f"{level}:{title.casefold()}"
            if heading_key == last_heading_key:
                continue

            lines_out.append(normalized_heading)
            active_heading_seen = True
            summary_added_for_active = False
            last_heading_key = heading_key
            continue

        if not active_heading_seen or summary_added_for_active:
            continue

        summary = _normalize_summary_line(line)
        if not summary:
            continue
        lines_out.append(summary)
        summary_added_for_active = True

    return "\n".join(lines_out)


def validate_outline_text(
    outline_text: str,
    *,
    required_main_section: str,
    required_subsection_under_main: str,
    max_level1_sections: int,
) -> list[str]:
    """Validate heading structure and summary-line constraints."""
    lines = [line.strip() for line in outline_text.splitlines() if line.strip()]
    if not lines:
        return ["Outline is empty."]

    violations: list[str] = []
    headings: list[HeadingEntry] = []
    heading_keys: set[str] = set()
    current_heading_idx: int | None = None
    current_level1_title: str = ""
    has_level1 = False

    main_section = (required_main_section or "").strip() or "Essence"
    sub_section = (required_subsection_under_main or "").strip() or "Definition"
    main_key = main_section.casefold()
    sub_key = sub_section.casefold()
    found_main = False
    found_sub_under_main = False

    for idx, line in enumerate(lines, start=1):
        match = HEADING_RE.match(line)
        if match:
            level = len(match.group(1))
            title = _normalize_title(match.group(2))
            if not title:
                violations.append(f"Line {idx} has an empty heading title.")
                continue
            if level > 2:
                violations.append(
                    f"Line {idx} uses heading level {level}, but only # and ## are allowed."
                )

            entry = HeadingEntry(level=level, title=title)
            headings.append(entry)
            current_heading_idx = len(headings) - 1

            dedupe_key = f"{level}:{title.casefold()}"
            if dedupe_key in heading_keys:
                violations.append(f"Duplicate heading detected: '{line}'.")
            heading_keys.add(dedupe_key)

            if level == 1:
                has_level1 = True
                current_level1_title = title
                if title.casefold() == main_key:
                    found_main = True
                if title.casefold() == sub_key:
                    violations.append(
                        f"Section '# {sub_section}' is invalid; '{sub_section}' must be a "
                        f"'##' subsection under '# {main_section}'."
                    )
            elif level == 2:
                if not has_level1:
                    violations.append(f"Line {idx} uses ## before any # heading.")
                if title.casefold() == sub_key:
                    if current_level1_title.casefold() == main_key:
                        found_sub_under_main = True
                    else:
                        violations.append(
                            f"'## {sub_section}' must appear under '# {main_section}', "
                            f"but found under '# {current_level1_title}'."
                        )
            continue

        if current_heading_idx is None:
            violations.append(f"Line {idx} contains text before any heading.")
            continue

        summary = _normalize_summary_line(line)
        if not summary:
            violations.append(f"Line {idx} is not a valid concise sentence.")
            continue

        current = headings[current_heading_idx]
        if current.summary is not None:
            violations.append(
                f"Heading '{current.title}' has multiple summary lines; only one is allowed."
            )
            continue
        current.summary = summary

    level1_count = sum(1 for item in headings if item.level == 1)
    if level1_count > max_level1_sections:
        violations.append(
            f"Found {level1_count} level-1 headings, exceeding maximum {max_level1_sections}."
        )

    # Summary constraints:
    # - `##` always needs exactly one concise sentence.
    # - `#` with children should have no sentence.
    # - `#` without children should have exactly one concise sentence.
    for idx, heading in enumerate(headings):
        if heading.level == 2:
            if heading.summary is None:
                violations.append(
                    f"Subsection '## {heading.title}' is missing its required concise sentence."
                )
            continue

        # level-1
        has_children = False
        for follower in headings[idx + 1 :]:
            if follower.level == 1:
                break
            if follower.level == 2:
                has_children = True
                break

        if has_children and heading.summary is not None:
            violations.append(
                f"Section '# {heading.title}' has subsections, so it must not include a summary sentence."
            )
        if not has_children and heading.summary is None:
            violations.append(
                f"Section '# {heading.title}' has no subsections, so it needs one concise sentence."
            )

    if not found_main:
        violations.append(f"Missing required level-1 section: '# {main_section}'.")
    if not found_sub_under_main:
        violations.append(
            f"Missing required subsection: '## {sub_section}' under '# {main_section}'."
        )

    return violations


def extract_heading_lines(outline_text: str) -> list[str]:
    """Return heading-only lines from outline text."""
    return [
        line.strip()
        for line in outline_text.splitlines()
        if line.strip() and HEADING_RE.match(line.strip())
    ]


def enforce_required_structure(
    outline_text: str,
    *,
    required_main_section: str,
    required_subsection_under_main: str,
) -> str:
    """Force required heading structure and summary-line rules into the outline."""
    main = (required_main_section or "").strip() or "Essence"
    sub = (required_subsection_under_main or "").strip() or "Definition"
    main_key = main.casefold()
    sub_key = sub.casefold()

    sections = _parse_sections(outline_text)

    # Remove invalid `# Definition` sections.
    sections = [section for section in sections if section.title.casefold() != sub_key]

    main_section_obj = None
    for section in sections:
        if section.title.casefold() == main_key:
            main_section_obj = section
            break

    if main_section_obj is None:
        main_section_obj = OutlineSection(title=main, summary=None, subsections=[])
        sections.insert(0, main_section_obj)

    if main_section_obj.subsections is None:
        main_section_obj.subsections = []

    definition_sub = None
    for subsection in main_section_obj.subsections:
        if subsection.title.casefold() == sub_key:
            definition_sub = subsection
            break
    if definition_sub is None:
        definition_sub = HeadingEntry(level=2, title=sub, summary=None)
        main_section_obj.subsections.insert(0, definition_sub)

    # Enforce summary rules and fill missing summaries deterministically.
    for section in sections:
        if section.subsections:
            section.summary = None
            for subsection in section.subsections:
                if not subsection.summary:
                    subsection.summary = _default_summary(subsection.title, level=2)
                else:
                    subsection.summary = _normalize_summary_line(subsection.summary)
        else:
            if not section.summary:
                section.summary = _default_summary(section.title, level=1)
            else:
                section.summary = _normalize_summary_line(section.summary)

    lines: list[str] = []
    for section in sections:
        lines.append(f"# {section.title}")
        if section.summary:
            lines.append(section.summary)
        for subsection in section.subsections or []:
            lines.append(f"## {subsection.title}")
            if subsection.summary:
                lines.append(subsection.summary)

    return "\n".join(lines)


def _parse_sections(outline_text: str) -> list[OutlineSection]:
    lines = [line.strip() for line in outline_text.splitlines() if line.strip()]
    sections: list[OutlineSection] = []
    current_section: OutlineSection | None = None
    current_entry_kind: str | None = None
    current_sub_idx: int | None = None

    for line in lines:
        match = HEADING_RE.match(line)
        if match:
            level = len(match.group(1))
            if level > 2:
                continue
            title = _normalize_title(match.group(2))
            if not title:
                continue

            if level == 1:
                current_section = OutlineSection(title=title, summary=None, subsections=[])
                sections.append(current_section)
                current_entry_kind = "section"
                current_sub_idx = None
            else:
                if current_section is None:
                    current_section = OutlineSection(
                        title="Miscellaneous",
                        summary=None,
                        subsections=[],
                    )
                    sections.append(current_section)
                current_section.subsections = current_section.subsections or []
                current_section.subsections.append(HeadingEntry(level=2, title=title, summary=None))
                current_entry_kind = "subsection"
                current_sub_idx = len(current_section.subsections) - 1
            continue

        summary = _normalize_summary_line(line)
        if not summary or current_section is None:
            continue
        if current_entry_kind == "section":
            if current_section.summary is None:
                current_section.summary = summary
        elif current_entry_kind == "subsection" and current_sub_idx is not None:
            target = current_section.subsections[current_sub_idx]
            if target.summary is None:
                target.summary = summary

    return sections


def _normalize_title(title: str) -> str:
    return " ".join(title.split())


def _normalize_summary_line(line: str) -> str | None:
    # Remove simple list markers if present.
    cleaned = re.sub(r"^[-*+]\s+", "", line.strip())
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return None

    # Keep only first sentence to enforce "one concise sentence".
    parts = SENTENCE_SPLIT_RE.split(cleaned)
    first = parts[0].strip() if parts else cleaned
    if not first:
        return None
    if not re.search(r"[.!?]$", first):
        first = f"{first}."

    word_count = len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", first))
    if word_count < 4:
        return None
    if word_count > 28:
        words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", first)[:28]
        first = " ".join(words).rstrip(".!?") + "."
    return first


def _default_summary(title: str, *, level: int) -> str:
    clean = _normalize_title(title)
    if clean.casefold() == "definition":
        return "This subsection defines the concept and clarifies its core meaning."
    if level == 2:
        return f"This subsection summarizes the main idea of {clean}."
    return f"This section summarizes the main idea of {clean}."

