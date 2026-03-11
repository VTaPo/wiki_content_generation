from __future__ import annotations

import argparse
import asyncio
import logging
from dataclasses import replace
from pathlib import Path

from .config import Step1Config
from .pipeline import run_initial_snippets, write_initial_snippets_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Step 1 pipeline: query web + crawl URLs + extract concept snippets."
    )
    parser.add_argument("concept", help="Concept name, e.g. 'Deep Learning'")
    parser.add_argument(
        "--output",
        default="outputs/initial_snippets.json",
        help="Output JSON path (default: outputs/initial_snippets.json)",
    )
    parser.add_argument(
        "--num-results",
        type=int,
        default=None,
        help="Search results per query (default from config: 10)",
    )
    parser.add_argument(
        "--crawl-concurrency",
        type=int,
        default=None,
        help="Max concurrent page fetches",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="LLM model for Crawl4AI built-in extraction (default: gpt-5-mini)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to YAML config file (default: config/step1.yml or STEP1_CONFIG_PATH)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging level (default: INFO).",
    )
    return parser


async def _run(args: argparse.Namespace) -> Path:
    cfg = Step1Config.from_yaml(args.config)
    if args.num_results is not None:
        cfg = replace(cfg, search_num_results=args.num_results)
    if args.crawl_concurrency is not None:
        cfg = replace(cfg, crawl_concurrency=args.crawl_concurrency)
    if args.llm_model is not None:
        cfg = replace(cfg, llm_model=args.llm_model)

    output = await run_initial_snippets(args.concept, config=cfg)
    return write_initial_snippets_json(output, args.output)


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    for noisy_logger in ("LiteLLM", "litellm", "openai", "httpx", "httpcore"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
    output_path = asyncio.run(_run(args))
    print(f"Initial snippets written to {output_path}")


if __name__ == "__main__":
    main()
