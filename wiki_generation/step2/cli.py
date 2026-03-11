from __future__ import annotations

import argparse
import asyncio
from dataclasses import replace
from pathlib import Path

from .config import Step2Config
from .pipeline import (
    run_outline_generation,
    write_outline_metadata_json,
    write_outline_text,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Step 2 pipeline: generate wiki outline from Step 1 snippets."
    )
    parser.add_argument(
        "step1_input",
        help="Path to Step 1 output JSON (e.g. outputs/initial_snippets.json)",
    )
    parser.add_argument(
        "--output",
        default="outputs/outline.txt",
        help="Outline text output path (default: outputs/outline.txt)",
    )
    parser.add_argument(
        "--metadata-output",
        default="outputs/outline_metadata.json",
        help="Outline metadata JSON path (default: outputs/outline_metadata.json)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to YAML config file (default: config/step2.yml or STEP2_CONFIG_PATH)",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="LLM model for outline generation (default from config)",
    )
    return parser


async def _run(args: argparse.Namespace) -> tuple[Path, Path]:
    cfg = Step2Config.from_yaml(args.config)
    if args.llm_model is not None:
        cfg = replace(cfg, llm_model=args.llm_model)

    result = await run_outline_generation(args.step1_input, config=cfg)
    outline_path = write_outline_text(result, args.output)
    metadata_path = write_outline_metadata_json(result, args.metadata_output)

    if result.violations_after_generation:
        print("Outline generated with unresolved validation warnings:")
        for violation in result.violations_after_generation:
            print(f"- {violation}")

    return outline_path, metadata_path


def main() -> None:
    args = build_parser().parse_args()
    outline_path, metadata_path = asyncio.run(_run(args))
    print(f"Outline written to {outline_path}")
    print(f"Outline metadata written to {metadata_path}")


if __name__ == "__main__":
    main()

