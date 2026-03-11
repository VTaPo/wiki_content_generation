from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .config import Step2Config
from .models import OutlineGenerationResult
from .outline_generator import OutlineGenerator
from .outline_rules import extract_heading_lines
from .snippet_loader import load_step1_corpus


async def run_outline_generation(
    step1_output_path: str | Path,
    *,
    config: Step2Config | None = None,
) -> OutlineGenerationResult:
    """Generate wiki outline from Step 1 snippets JSON."""
    cfg = config or Step2Config.from_yaml()
    corpus = load_step1_corpus(step1_output_path)

    generator = OutlineGenerator(cfg)
    generated = await generator.generate(
        concept=corpus.concept,
        snippets=corpus.snippets,
    )

    headings = extract_heading_lines(generated.outline_text)
    if not headings:
        raise ValueError("Generated outline is empty after normalization.")

    return OutlineGenerationResult(
        concept=corpus.concept,
        outline_text=generated.outline_text,
        headings=headings,
        snippet_count=len(corpus.snippets),
        generated_at=datetime.now(timezone.utc).isoformat(),
        used_snippet_count=generated.used_snippet_count,
        violations_after_generation=generated.violations,
        repaired=generated.repaired,
    )


def write_outline_text(result: OutlineGenerationResult, destination: str | Path) -> Path:
    """Write plain outline markdown text."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.outline_text + "\n", encoding="utf-8")
    return path


def write_outline_metadata_json(
    result: OutlineGenerationResult, destination: str | Path
) -> Path:
    """Write outline metadata JSON for downstream modules."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path

