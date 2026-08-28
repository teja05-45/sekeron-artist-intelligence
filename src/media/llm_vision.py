"""Optional LLM-based image captioning, used ONLY to *enrich* evidence, never
to replace the deterministic evidence in src/media/image.py.

Disabled by default. Enable with ENABLE_LLM_VISION=true and a provider key
(see .env.example). Not exercised in this build's sandbox (no network egress
to api.groq.com / generativelanguage.googleapis.com is available here) --
this module is implemented and unit-testable, but the shipped outputs were
generated with ENABLE_LLM_VISION unset, i.e. purely from the deterministic
path. See AI_USAGE.md and README.md "LLM usage" for the full disclosure.

Design:
  - Groq currently has no public vision-capable chat model in its free tier
    as of this build, so only Gemini is wired for actual image input; Groq
    is wired for text-only enrichment (e.g. summarising a long bio) as a
    secondary use, selectable via LLM_PROVIDER.
  - Every LLM response is parsed as JSON and validated with a Pydantic model
    (LLMImageCaption). Any validation failure, timeout, or missing key
    results in returning None -- the caller MUST fall back to the
    deterministic observation, never invent a caption.
  - The LLM is never allowed to invent a source filename: the filename is
    supplied by our code, not asked of the model.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)


class LLMImageCaption(BaseModel):
    subject_description: str
    setting_guess: str | None = None
    lighting_notes: str | None = None
    confidence_self_assessed: float  # model's own stated confidence, 0-1


def llm_vision_enabled() -> bool:
    return os.getenv("ENABLE_LLM_VISION", "false").lower() in ("1", "true", "yes")


def _get_provider() -> str:
    return os.getenv("LLM_PROVIDER", "gemini").lower()


def caption_image_with_llm(image_path: Path) -> LLMImageCaption | None:
    """Best-effort LLM captioning. Returns None on ANY failure (missing key,
    network error, malformed response) so callers always have a safe
    deterministic fallback path -- see src/intelligence/capabilities.py."""
    if not llm_vision_enabled():
        return None

    provider = _get_provider()
    try:
        if provider == "gemini":
            return _caption_with_gemini(image_path)
        elif provider == "groq":
            logger.warning(
                "LLM_PROVIDER=groq has no vision-capable model wired in this "
                "build; skipping LLM captioning for %s.", image_path.name,
            )
            return None
        else:
            logger.warning("Unknown LLM_PROVIDER=%s; skipping LLM captioning.", provider)
            return None
    except Exception as exc:  # noqa: BLE001 - any failure must degrade gracefully
        logger.warning("LLM vision captioning failed for %s: %s", image_path.name, exc)
        return None


def _caption_with_gemini(image_path: Path) -> LLMImageCaption | None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        logger.warning("GEMINI_API_KEY not set; skipping LLM captioning.")
        return None

    try:
        import google.generativeai as genai
    except ImportError:
        logger.warning(
            "google-generativeai not installed (see requirements.txt comment); "
            "skipping LLM captioning."
        )
        return None

    genai.configure(api_key=api_key)
    model_name = os.getenv("MODEL_NAME", "gemini-1.5-flash")
    model = genai.GenerativeModel(model_name)

    prompt = (
        "Describe this photograph in strictly factual, observable terms only. "
        "Do NOT infer professionalism, skill level, emotion, or identity. "
        "Respond with ONLY a JSON object, no markdown fences, matching exactly: "
        '{"subject_description": str, "setting_guess": str or null, '
        '"lighting_notes": str or null, "confidence_self_assessed": float 0-1}'
    )

    with open(image_path, "rb") as f:
        image_bytes = f.read()

    response = model.generate_content(
        [prompt, {"mime_type": "image/jpeg", "data": image_bytes}],
        request_options={"timeout": 20},
    )
    raw_text = response.text.strip()
    raw_text = raw_text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()

    try:
        data = json.loads(raw_text)
        return LLMImageCaption.model_validate(data)
    except (json.JSONDecodeError, ValidationError) as exc:
        logger.warning("LLM response failed schema validation for %s: %s", image_path.name, exc)
        return None
