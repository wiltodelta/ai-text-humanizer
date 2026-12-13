"""
title: Humanize Text (Local Ollama - RAIW AI Text Humanizer)
author: wiltodelta
author_url: https://github.com/wiltodelta/ai-text-humanizer
funding_url: https://github.com/sponsors/wiltodelta
version: 0.1.0
license: Apache-2.0
description: 1-click Humanize button for Open WebUI via local Ollama (wiltodelta/ai-text-humanizer, 9 langs).
"""

from __future__ import annotations

import logging
from typing import Any

import httpx
from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "Rewrite the user's passage into natural, authentic human prose in the same language. "
    "Preserve every concrete fact, number, date, percentage, proper noun, technical identifier, "
    "polarity, causal claim, and Markdown structure with 100% fidelity. "
    "Do not add new facts, omit existing facts, or include preamble."
)


class Action:
    class Valves(BaseModel):
        ollama_url: str = Field(
            default="http://host.docker.internal:11434",
            description="Base URL of your local Ollama server (use http://localhost:11434 if not in Docker).",
        )
        model: str = Field(
            default="hf.co/wiltodelta/ai-text-humanizer:Q4_K_M",
            description="Local Ollama model tag (run `ollama pull hf.co/wiltodelta/ai-text-humanizer:Q4_K_M` first).",
        )
        temperature: float = Field(default=0.7, description="Sampling temperature.")
        timeout_seconds: float = Field(default=120.0, description="HTTP request timeout in seconds.")

    def __init__(self) -> None:
        self.valves = self.Valves()

    async def action(
        self,
        body: dict[str, Any],
        __user__: dict[str, Any] | None = None,
        __event_emitter__: Any = None,
        __event_call__: Any = None,
    ) -> dict[str, Any] | None:
        del __user__, __event_call__
        messages = body.get("messages") or []
        if not messages:
            return None
        target_text = str(messages[-1].get("content") or "").strip()
        if not target_text:
            return None

        if __event_emitter__:
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {"description": f"Humanizing via {self.valves.model}...", "done": False},
                }
            )

        url = f"{self.valves.ollama_url.rstrip('/')}/api/chat"
        payload = {
            "model": self.valves.model,
            "stream": False,
            "options": {"temperature": self.valves.temperature, "top_p": 0.9},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": target_text},
            ],
        }
        try:
            async with httpx.AsyncClient(timeout=self.valves.timeout_seconds) as client:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                rewritten = str(resp.json().get("message", {}).get("content") or "").strip()
        except Exception as exc:
            log.exception("Ollama humanize request failed")
            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {"description": f"Humanize failed: {exc}", "done": True},
                    }
                )
            return None

        if __event_emitter__:
            if rewritten:
                await __event_emitter__({"type": "replace", "data": {"content": rewritten}})
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {"description": "Humanized locally with RAIW AI Text Humanizer.", "done": True},
                }
            )
        return {"content": rewritten}
