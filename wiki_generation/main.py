from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from wiki_generation.step1.config import Step1Config
from wiki_generation.step1.pipeline import run_initial_snippets, write_initial_snippets_json
from wiki_generation.step2.config import Step2Config
from wiki_generation.step2.pipeline import (
    run_outline_generation,
    write_outline_metadata_json,
    write_outline_text,
)
from wiki_generation.step3.config import Step3Config
from wiki_generation.step3.pipeline import run_full_snippet_collection, write_full_snippets_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wiki generation pipeline runner (step modes + full mode)."
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging level for pipeline execution (default: INFO).",
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # Step 1 only
    step1 = subparsers.add_parser("step1", help="Run Step 1 (initial snippets)")
    step1.add_argument("concept", help="Concept name")
    step1.add_argument("--step1-config", default="config/step1.yml", help="Step1 config path")
    step1.add_argument(
        "--step1-output",
        default="outputs/initial_snippets.json",
        help="Step1 output JSON path",
    )

    # Step 2 only
    step2 = subparsers.add_parser("step2", help="Run Step 2 (outline generation)")
    step2.add_argument(
        "--step1-input",
        default="outputs/initial_snippets.json",
        help="Step1 output JSON path",
    )
    step2.add_argument("--step2-config", default="config/step2.yml", help="Step2 config path")
    step2.add_argument("--outline-output", default="outputs/outline.txt", help="Outline text path")
    step2.add_argument(
        "--outline-metadata-output",
        default="outputs/outline_metadata.json",
        help="Outline metadata JSON path",
    )

    # Step 3 only
    step3 = subparsers.add_parser("step3", help="Run Step 3 (full snippets collection)")
    step3.add_argument("--outline-input", default="outputs/outline.txt", help="Outline text path")
    step3.add_argument(
        "--step1-input",
        default="outputs/initial_snippets.json",
        help="Step1 output JSON path",
    )
    step3.add_argument("--step3-config", default="config/step3.yml", help="Step3 config path")
    step3.add_argument(
        "--final-output",
        default="outputs/final_snippets.json",
        help="Final merged snippets JSON path",
    )

    # Full mode
    full = subparsers.add_parser("full", help="Run all steps end-to-end")
    full.add_argument("concept", help="Concept name")
    full.add_argument("--step1-config", default="config/step1.yml", help="Step1 config path")
    full.add_argument("--step2-config", default="config/step2.yml", help="Step2 config path")
    full.add_argument("--step3-config", default="config/step3.yml", help="Step3 config path")
    full.add_argument(
        "--step1-output",
        default="outputs/initial_snippets.json",
        help="Step1 output JSON path",
    )
    full.add_argument("--outline-output", default="outputs/outline.txt", help="Outline text path")
    full.add_argument(
        "--outline-metadata-output",
        default="outputs/outline_metadata.json",
        help="Outline metadata JSON path",
    )
    full.add_argument(
        "--final-output",
        default="outputs/final_snippets.json",
        help="Final merged snippets JSON path",
    )

    return parser


async def _run_step1(args: argparse.Namespace) -> Path:
    cfg = Step1Config.from_yaml(args.step1_config)
    result = await run_initial_snippets(args.concept, config=cfg)
    return write_initial_snippets_json(result, args.step1_output)


async def _run_step2(args: argparse.Namespace) -> tuple[Path, Path]:
    cfg = Step2Config.from_yaml(args.step2_config)
    result = await run_outline_generation(args.step1_input, config=cfg)
    outline_path = write_outline_text(result, args.outline_output)
    meta_path = write_outline_metadata_json(result, args.outline_metadata_output)
    return outline_path, meta_path


async def _run_step3(args: argparse.Namespace) -> Path:
    cfg = Step3Config.from_yaml(args.step3_config)
    result = await run_full_snippet_collection(
        outline_path=args.outline_input,
        step1_output_path=args.step1_input,
        config=cfg,
    )
    return write_full_snippets_json(result, args.final_output)


async def _run_full(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    step1_cfg = Step1Config.from_yaml(args.step1_config)
    step1_result = await run_initial_snippets(args.concept, config=step1_cfg)
    step1_path = write_initial_snippets_json(step1_result, args.step1_output)

    step2_cfg = Step2Config.from_yaml(args.step2_config)
    step2_result = await run_outline_generation(step1_path, config=step2_cfg)
    outline_path = write_outline_text(step2_result, args.outline_output)
    outline_meta_path = write_outline_metadata_json(step2_result, args.outline_metadata_output)

    step3_cfg = Step3Config.from_yaml(args.step3_config)
    step3_result = await run_full_snippet_collection(
        outline_path=outline_path,
        step1_output_path=step1_path,
        config=step3_cfg,
    )
    final_path = write_full_snippets_json(step3_result, args.final_output)
    return step1_path, outline_path, outline_meta_path, final_path


async def _dispatch(args: argparse.Namespace) -> None:
    if args.mode == "step1":
        step1_path = await _run_step1(args)
        print(f"Step1 output: {step1_path}")
        return

    if args.mode == "step2":
        outline_path, meta_path = await _run_step2(args)
        print(f"Outline: {outline_path}")
        print(f"Outline metadata: {meta_path}")
        return

    if args.mode == "step3":
        final_path = await _run_step3(args)
        print(f"Final snippets: {final_path}")
        return

    if args.mode == "full":
        step1_path, outline_path, meta_path, final_path = await _run_full(args)
        print(f"Step1 output: {step1_path}")
        print(f"Outline: {outline_path}")
        print(f"Outline metadata: {meta_path}")
        print(f"Final snippets: {final_path}")
        return

    raise ValueError(f"Unsupported mode: {args.mode}")


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    for noisy_logger in ("LiteLLM", "litellm", "openai", "httpx", "httpcore"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
    asyncio.run(_dispatch(args))


if __name__ == "__main__":
    main()
