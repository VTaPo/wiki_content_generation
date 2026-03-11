from __future__ import annotations

from typing import Sequence


def select_snippets_for_prompt(
    snippets: Sequence[str],
    *,
    max_snippets: int,
    max_chars: int,
) -> list[str]:
    """Select snippet subset under count/token budget while preserving order."""
    if max_snippets < 1:
        return []
    if max_chars < 1:
        return []

    selected: list[str] = []
    total_chars = 0

    for snippet in snippets:
        clean = " ".join(snippet.split())
        if not clean:
            continue
        if len(selected) >= max_snippets:
            break

        line_cost = len(clean) + 16  # reserve small overhead for numbering/formatting
        if selected and total_chars + line_cost > max_chars:
            break
        if not selected and line_cost > max_chars:
            selected.append(clean[:max_chars].strip())
            break

        selected.append(clean)
        total_chars += line_cost

    return selected


def build_outline_prompt(
    *,
    concept: str,
    snippets: Sequence[str],
    required_main_section: str,
    required_subsection_under_main: str,
    max_level1_sections: int,
) -> str:
    """Build ordered instruction prompt for wiki outline generation."""
    main_section = (required_main_section or "").strip() or "Essence"
    sub_section = (required_subsection_under_main or "").strip() or "Definition"
    snippet_block = _format_snippet_block(snippets)

    return (
        f"You are writing a Wikipedia-style outline for the concept: {concept}\n\n"
        "Use only the evidence snippets below. Do not add external information.\n\n"
        "Follow these requirements in order:\n"
        "1. Output format:\n"
        "   - Return plain text only.\n"
        "   - Use Markdown headings for section titles, plus summary lines under headings when required.\n"
        "   - Allowed heading levels are only `#` and `##` (no `###` or deeper).\n"
        "2. Required fixed structure:\n"
        f"   - Must include the exact heading `# {main_section}`.\n"
        f"   - Must include the exact heading `## {sub_section}` as a subsection under `# {main_section}`.\n"
        f"   - You may add other `##` subsections under `# {main_section}` when evidence clearly supports them.\n"
        f"   - Do not force extra subsections under `# {main_section}` if evidence is weak.\n"
        f"   - Do not create `# {sub_section}` as a level-1 section.\n"
        "3. Summary-line requirements:\n"
        "   - Write exactly one concise sentence (1 sentence) under each `##` subsection.\n"
        "   - For any `#` section without `##` subsections, write exactly one concise sentence under it.\n"
        "   - For any `#` section with `##` subsections, do not write a sentence under that `#` section.\n"
        "4. Structure constraints:\n"
        f"   - Maximum {max_level1_sections} level-1 sections (`#`).\n"
        "   - A `##` heading can appear only under a preceding `#` heading.\n"
        "   - Do not create duplicate or overlapping headings.\n"
        "5. Evidence grounding:\n"
        "   - Every heading must be supported by the snippets.\n"
        "   - Every summary sentence must be supported by the snippets.\n"
        "   - If evidence is weak, use broader wording instead of inventing details.\n"
        "6. Section ordering:\n"
        "   - Arrange sections in a logical reading flow from core concept to later details.\n\n"
        "Evidence snippets:\n"
        f"{snippet_block}"
    )


def build_outline_repair_prompt(
    *,
    concept: str,
    invalid_outline: str,
    violations: Sequence[str],
    snippets: Sequence[str],
    required_main_section: str,
    required_subsection_under_main: str,
    max_level1_sections: int,
) -> str:
    """Prompt for repairing invalid outline output into the required format."""
    violations_block = "\n".join(f"- {violation}" for violation in violations)
    base_prompt = build_outline_prompt(
        concept=concept,
        snippets=snippets,
        required_main_section=required_main_section,
        required_subsection_under_main=required_subsection_under_main,
        max_level1_sections=max_level1_sections,
    )
    return (
        f"{base_prompt}\n\n"
        "The previous draft is invalid. Fix it while keeping evidence-grounded sections only.\n"
        "Validation issues:\n"
        f"{violations_block}\n\n"
        "Invalid draft:\n"
        f"{invalid_outline}\n"
    )


def _format_snippet_block(snippets: Sequence[str]) -> str:
    lines = []
    for idx, snippet in enumerate(snippets, start=1):
        lines.append(f"[S{idx:03d}] {snippet}")
    return "\n".join(lines) if lines else "(no snippets)"
