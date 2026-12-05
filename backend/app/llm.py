"""Pont entre l'application et un fournisseur de modèle de langage.

Le projet parle le format d'API OpenAI. Un fournisseur qui implémente ce format
peut être choisi par configuration sans changer l'agent ni le code RAG.
"""
from typing import Any, Protocol

from openai import OpenAI

from .config import Settings


class LLM(Protocol):
    """Contrat minimal attendu par le reste du code, utile aussi aux faux LLM de test."""

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> Any: ...


class OpenAICompatibleLLM:
    """Implémentation réelle du contrat `LLM`, basée sur le SDK OpenAI."""

    def __init__(self, s: Settings):
        """Prépare le client avec l'URL, la clé et le modèle configurés."""
        self.client = OpenAI(base_url=s.llm_base_url, api_key=s.llm_api_key or "missing")
        self.model, self.temperature = s.llm_model, s.llm_temperature

    def chat(self, messages: list[dict], tools: list[dict] | None = None):
        """Envoie les messages au modèle et renvoie son message (texte ou outils)."""
        kwargs = {"tools": tools, "tool_choice": "auto"} if tools else {}
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=self.temperature, **kwargs)
        return resp.choices[0].message
