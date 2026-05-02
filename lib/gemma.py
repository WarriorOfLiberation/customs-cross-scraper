"""Async client for a local vLLM Gemma server (OpenAI-compatible).

Defaults assume vLLM was launched with `--port 8000` and the OpenAI-compat layer
enabled (the default). Pass --base-url and --model to stage_b/stage_c if your
setup differs.

Structured output: requests `response_format={"type": "json_object"}` and, when a
schema is provided, additionally sends vLLM's `guided_json` extra so the server
can enforce the schema via xgrammar/lm-format-enforcer. The OpenAI client itself
ignores unknown fields, but vLLM honors them.
"""
from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import httpx

DEFAULT_BASE_URL = os.environ.get("GEMMA_BASE_URL", "http://localhost:8005/v1")
DEFAULT_MODEL = os.environ.get("GEMMA_MODEL", "google/gemma-4-26B-A4B-it")


class GemmaClient:
    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        api_key: str = "EMPTY",
        timeout: float = 600.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=timeout,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def health(self) -> bool:
        try:
            r = await self._client.get("/models")
            return r.status_code == 200
        except Exception:
            return False

    async def chat_json(
        self,
        system: str,
        user: str,
        *,
        schema: dict[str, Any] | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
        retries: int = 3,
    ) -> dict[str, Any]:
        """Call /v1/chat/completions and return parsed JSON.

        Retries up to `retries` times on transport / non-JSON output.
        """
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        if schema is not None:
            # vLLM-specific: enforce the schema with guided decoding.
            body["guided_json"] = schema

        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                r = await self._client.post("/chat/completions", json=body)
                r.raise_for_status()
                content = r.json()["choices"][0]["message"]["content"]
                return json.loads(content)
            except json.JSONDecodeError as e:
                last_err = e
                # Strengthen the system prompt and retry once
                if attempt < retries - 1:
                    body["messages"][0]["content"] = (
                        system + "\n\nIMPORTANT: respond with VALID JSON only. No prose, no markdown."
                    )
                    await asyncio.sleep(1)
                    continue
            except (httpx.HTTPError, KeyError) as e:
                last_err = e
                if attempt < retries - 1:
                    await asyncio.sleep(2 * (attempt + 1))
                    continue
        raise RuntimeError(f"Gemma call failed after {retries} attempts: {last_err}")
