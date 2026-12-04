"""Client LLM agnostique du fournisseur (API compatible OpenAI)."""
from typing import Any, Protocol

from openai import OpenAI

from .config import Settings


class LLM(Protocol):
    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> Any: ...


class OpenAICompatibleLLM:
    def __init__(self, s: Settings):
        self.client = OpenAI(base_url=s.llm_base_url, api_key=s.llm_api_key or "missing")
        self.model, self.temperature = s.llm_model, s.llm_temperature

    def chat(self, messages: list[dict], tools: list[dict] | None = None):
        kwargs = {"tools": tools, "tool_choice": "auto"} if tools else {}
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=self.temperature, **kwargs)
        return resp.choices[0].message
