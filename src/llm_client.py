"""Gemini API client wrapper using the official google-genai SDK with offline fallback."""

from __future__ import annotations

import os
from typing import Any, Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel

try:
    from google import genai
    from google.genai import types
    HAS_GOOGLE_GENAI = True
except ImportError:
    genai = None  # type: ignore
    types = None  # type: ignore
    HAS_GOOGLE_GENAI = False


T = TypeVar("T", bound=BaseModel)


class GeminiClientWrapper:
    """Thin wrapper around google.genai.Client supporting structured JSON and offline fallback."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        embedding_model: str | None = None,
    ) -> None:
        load_dotenv()
        resolved_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self.api_key = resolved_key
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        self.embedding_model = embedding_model or os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
        self.client: Any = None

        if resolved_key and HAS_GOOGLE_GENAI:
            self.client = genai.Client(api_key=resolved_key)

    @property
    def is_live(self) -> bool:
        return self.client is not None

    def generate_text(
        self,
        prompt: str,
        system_instruction: str,
        temperature: float = 0.2,
        max_output_tokens: int = 1200,
    ) -> str:
        if not self.is_live:
            raise RuntimeError("Gemini client is not initialized (missing GEMINI_API_KEY).")
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            ),
        )
        return (response.text or "").strip()

    def generate_structured(
        self,
        prompt: str,
        system_instruction: str,
        schema_model: Type[T],
        temperature: float = 0.1,
    ) -> T:
        if not self.is_live:
            raise RuntimeError("Gemini client is not initialized (missing GEMINI_API_KEY).")
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=temperature,
                response_mime_type="application/json",
                response_json_schema=schema_model.model_json_schema(),
            ),
        )
        return schema_model.model_validate_json(response.text)
