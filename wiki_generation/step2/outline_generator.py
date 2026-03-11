from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
from typing import Sequence

from openai import AsyncOpenAI

from .config import Step2Config
from .outline_rules import (
    enforce_required_structure,
    normalize_outline_text,
    validate_outline_text,
)
from .prompt_builder import (
    build_outline_prompt,
    build_outline_repair_prompt,
    select_snippets_for_prompt,
)


logger = logging.getLogger(__name__)


@dataclass(slots=True, frozen=True)
class GeneratedOutline:
    outline_text: str
    used_snippet_count: int
    violations: list[str]
    repaired: bool


class OutlineGenerator:
    """LLM-backed outline generator with post-validation and optional repair."""

    def __init__(self, config: Step2Config):
        self._config = config
        self._client = AsyncOpenAI(api_key=config.openai_api_key)

    async def generate(
        self,
        *,
        concept: str,
        snippets: Sequence[str],
    ) -> GeneratedOutline:
        selected_snippets = select_snippets_for_prompt(
            snippets,
            max_snippets=self._config.input_max_snippets,
            max_chars=self._config.input_max_chars,
        )
        if not selected_snippets:
            raise ValueError("No snippets available after input truncation limits.")

        prompt = build_outline_prompt(
            concept=concept,
            snippets=selected_snippets,
            required_main_section=self._config.required_main_section,
            required_subsection_under_main=self._config.required_subsection_under_main,
            max_level1_sections=self._config.max_level1_sections,
        )
        raw_outline = await self._ask_llm(prompt)
        normalized = normalize_outline_text(raw_outline)
        violations = validate_outline_text(
            normalized,
            required_main_section=self._config.required_main_section,
            required_subsection_under_main=self._config.required_subsection_under_main,
            max_level1_sections=self._config.max_level1_sections,
        )

        repaired = False
        if violations and self._config.repair_invalid_outline:
            repaired = True
            repair_prompt = build_outline_repair_prompt(
                concept=concept,
                invalid_outline=normalized or raw_outline,
                violations=violations,
                snippets=selected_snippets,
                required_main_section=self._config.required_main_section,
                required_subsection_under_main=self._config.required_subsection_under_main,
                max_level1_sections=self._config.max_level1_sections,
            )
            repaired_raw = await self._ask_llm(repair_prompt)
            repaired_normalized = normalize_outline_text(repaired_raw)
            repaired_violations = validate_outline_text(
                repaired_normalized,
                required_main_section=self._config.required_main_section,
                required_subsection_under_main=self._config.required_subsection_under_main,
                max_level1_sections=self._config.max_level1_sections,
            )
            if len(repaired_violations) <= len(violations):
                normalized = repaired_normalized
                violations = repaired_violations

        normalized = enforce_required_structure(
            normalized,
            required_main_section=self._config.required_main_section,
            required_subsection_under_main=self._config.required_subsection_under_main,
        )
        violations = validate_outline_text(
            normalized,
            required_main_section=self._config.required_main_section,
            required_subsection_under_main=self._config.required_subsection_under_main,
            max_level1_sections=self._config.max_level1_sections,
        )

        return GeneratedOutline(
            outline_text=normalized,
            used_snippet_count=len(selected_snippets),
            violations=violations,
            repaired=repaired,
        )

    async def _ask_llm(self, prompt: str) -> str:
        model = self._config.llm_model
        token_kwarg = _max_tokens_kwarg(model, self._config.llm_max_completion_tokens)
        try:
            request_kwargs = {
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a strict Wikipedia-outline generator. "
                            "Follow formatting and structural constraints exactly."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                **token_kwarg,
            }
            if _supports_custom_temperature(model):
                request_kwargs["temperature"] = self._config.llm_temperature
            elif abs(float(self._config.llm_temperature) - 1.0) > 1e-9:
                logger.debug(
                    "[Step2] Ignoring llm.temperature=%s for model=%s (fixed default only).",
                    self._config.llm_temperature,
                    model,
                )
            response = await asyncio.wait_for(
                self._client.chat.completions.create(**request_kwargs),
                timeout=self._config.llm_timeout_s,
            )
        except asyncio.TimeoutError as exc:
            raise TimeoutError(
                f"Outline generation timed out after {self._config.llm_timeout_s}s."
            ) from exc
        except Exception as exc:  # pragma: no cover - runtime integration path
            raise RuntimeError(f"Outline generation failed: {exc}") from exc

        return (response.choices[0].message.content or "").strip()


def _max_tokens_kwarg(model: str, n: int) -> dict:
    bare = model.split("/")[-1].lower()
    if bare.startswith(("o1", "o2", "o3", "o4", "gpt-5")):
        return {"max_completion_tokens": n}
    return {"max_tokens": n}


def _supports_custom_temperature(model: str) -> bool:
    bare = model.split("/")[-1].lower()
    return not bare.startswith(("o1", "o2", "o3", "o4", "gpt-5"))
