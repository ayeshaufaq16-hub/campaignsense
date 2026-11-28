"""LLM layer with tool calling.

Provider is chosen by the LLM_PROVIDER env var: "gemini" or "offline".
New providers plug in by implementing the Provider protocol (a native
tool-calling loop that returns the final text).
A daily call cap protects against runaway cost.
"""

from __future__ import annotations

import datetime as dt
import os
import threading
import time
from collections.abc import Callable
from typing import Any, Protocol

import httpx

from .tools import TOOL_SPECS

ToolRunner = Callable[[str, dict[str, Any]], tuple[str, dict[str, Any]]]


class LLMError(RuntimeError):
    pass


class CallBudget:
    """Process-wide cap on LLM calls per UTC day."""

    def __init__(self, cap: int):
        self.cap = cap
        self._day = dt.datetime.now(dt.UTC).date()
        self._used = 0
        self._lock = threading.Lock()

    def take(self) -> None:
        with self._lock:
            today = dt.datetime.now(dt.UTC).date()
            if today != self._day:
                self._day, self._used = today, 0
            if self._used >= self.cap:
                raise LLMError("Daily LLM call cap reached; try demo mode or come back tomorrow.")
            self._used += 1


BUDGET = CallBudget(int(os.getenv("LLM_DAILY_CALL_CAP", "200")))


class Provider(Protocol):
    name: str

    def run(self, system: str, user: str, run_tool: ToolRunner, max_steps: int = 8) -> str: ...


RETRYABLE = {429, 500, 503}
RETRY_WAITS_S = [2.0, 4.0]


class GeminiProvider:
    name = "gemini"

    def __init__(self) -> None:
        self.key = os.getenv("GEMINI_API_KEY", "")
        self.model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        self.thinking_level = os.getenv("GEMINI_THINKING_LEVEL", "low")
        if not self.key:
            raise LLMError("GEMINI_API_KEY is not set.")

    def run(self, system: str, user: str, run_tool: ToolRunner, max_steps: int = 8) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        decls = [
            {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}
            for t in TOOL_SPECS
        ]
        contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": user}]}]
        with httpx.Client(timeout=60) as client:
            for _ in range(max_steps):
                body = {
                    "systemInstruction": {"parts": [{"text": system}]},
                    "contents": contents,
                    "tools": [{"functionDeclarations": decls}],
                    # Low thinking keeps each call fast; the tools do the heavy analysis.
                    "generationConfig": {
                        "temperature": 0.2,
                        "thinkingConfig": {"thinkingLevel": self.thinking_level},
                    },
                }
                # Retry briefly when Gemini is overloaded or rate-limited.
                for attempt, wait in enumerate(RETRY_WAITS_S + [None]):
                    BUDGET.take()
                    try:
                        resp = client.post(url, headers={"x-goog-api-key": self.key},
                                           json=body)
                    except httpx.HTTPError as exc:
                        raise LLMError(f"Gemini request failed: {type(exc).__name__}") from exc
                    if resp.status_code not in RETRYABLE or wait is None:
                        break
                    time.sleep(wait * (attempt + 1))
                if resp.status_code != 200:
                    raise LLMError(f"Gemini error {resp.status_code}: {resp.text[:300]}")
                try:
                    cand = resp.json()["candidates"][0]["content"]
                except (KeyError, IndexError, ValueError) as exc:
                    raise LLMError("Gemini returned no usable answer (possibly blocked).") from exc
                parts = cand.get("parts", [])
                calls = [p["functionCall"] for p in parts if "functionCall" in p]
                if not calls:
                    return "".join(p.get("text", "") for p in parts)
                contents.append(cand)
                replies = []
                for c in calls:
                    eid, result = run_tool(c["name"], dict(c.get("args") or {}))
                    replies.append(
                        {"functionResponse": {"name": c["name"],
                                              "response": {"evidence_id": eid, "result": result}}}
                    )
                contents.append({"role": "user", "parts": replies})
        raise LLMError("Agent did not finish within the step limit.")


def get_provider(name: str | None = None) -> Provider | None:
    """Return a live provider, or None for the offline report writer."""
    choice = (name or os.getenv("LLM_PROVIDER") or "offline").lower()
    if choice == "gemini":
        return GeminiProvider()
    return None
