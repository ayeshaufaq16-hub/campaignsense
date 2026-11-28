"""Model-agnostic LLM layer with tool calling.

Provider is chosen by the LLM_PROVIDER env var: "gemini", "claude" or "offline".
Each provider runs its own native tool-calling loop and returns the final text.
A daily call cap protects against runaway cost.
"""

from __future__ import annotations

import datetime as dt
import os
import threading
from collections.abc import Callable
from typing import Any, Protocol

import httpx

from .tools import TOOL_SPECS, to_json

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


def _tool_message(evidence_id: str, result: dict[str, Any]) -> str:
    return to_json({"evidence_id": evidence_id, "result": result})


class GeminiProvider:
    name = "gemini"

    def __init__(self) -> None:
        self.key = os.getenv("GEMINI_API_KEY", "")
        self.model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        if not self.key:
            raise LLMError("GEMINI_API_KEY is not set.")

    def run(self, system: str, user: str, run_tool: ToolRunner, max_steps: int = 8) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        decls = [
            {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}
            for t in TOOL_SPECS
        ]
        contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": user}]}]
        with httpx.Client(timeout=90) as client:
            for _ in range(max_steps):
                BUDGET.take()
                resp = client.post(
                    url,
                    headers={"x-goog-api-key": self.key},
                    json={
                        "systemInstruction": {"parts": [{"text": system}]},
                        "contents": contents,
                        "tools": [{"functionDeclarations": decls}],
                        "generationConfig": {"temperature": 0.2},
                    },
                )
                if resp.status_code != 200:
                    raise LLMError(f"Gemini error {resp.status_code}: {resp.text[:300]}")
                cand = resp.json()["candidates"][0]["content"]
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


class ClaudeProvider:
    name = "claude"

    def __init__(self) -> None:
        import anthropic

        if not os.getenv("ANTHROPIC_API_KEY"):
            raise LLMError("ANTHROPIC_API_KEY is not set.")
        self.client = anthropic.Anthropic()
        self.model = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")

    def run(self, system: str, user: str, run_tool: ToolRunner, max_steps: int = 8) -> str:
        tools = [
            {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
            for t in TOOL_SPECS
        ]
        messages: list[dict[str, Any]] = [{"role": "user", "content": user}]
        for _ in range(max_steps):
            BUDGET.take()
            response = self.client.beta.messages.create(  # type: ignore[call-overload]
                model=self.model,
                max_tokens=16000,
                system=system,
                tools=tools,
                messages=messages,
                output_config={"effort": "medium"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
            if response.stop_reason == "refusal":
                raise LLMError("The model declined this request.")
            # Pass the full content back unchanged (keeps thinking blocks valid).
            messages.append({"role": "assistant", "content": response.content})
            tool_uses = [b for b in response.content if b.type == "tool_use"]
            if response.stop_reason != "tool_use" or not tool_uses:
                return "".join(b.text for b in response.content if b.type == "text")
            results = []
            for b in tool_uses:
                eid, result = run_tool(b.name, dict(b.input or {}))
                results.append(
                    {"type": "tool_result", "tool_use_id": b.id,
                     "content": _tool_message(eid, result),
                     "is_error": "error" in result}
                )
            messages.append({"role": "user", "content": results})
        raise LLMError("Agent did not finish within the step limit.")


def get_provider(name: str | None = None) -> Provider | None:
    """Return a live provider, or None for the offline report writer."""
    choice = (name or os.getenv("LLM_PROVIDER") or "offline").lower()
    if choice == "gemini":
        return GeminiProvider()
    if choice == "claude":
        return ClaudeProvider()
    return None
