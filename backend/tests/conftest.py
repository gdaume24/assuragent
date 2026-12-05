import json
import re
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import settings
from app.ingest import load_documents
from app.store import VectorStore


class HashEmbedder:
    """Embedder déterministe (sac de mots haché) : tests rapides, sans modèle à télécharger."""

    def embed(self, texts):
        """Fabrique des vecteurs simples à partir des mots, suffisants pour les tests."""
        out = np.zeros((len(texts), 512), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w{4,}", t.lower()):
                out[i, hash(w) % 512] += 1
        return out


class ScriptedLLM:
    """LLM factice qui rejoue une suite de réponses (texte ou appels d'outils)."""

    def __init__(self, script):
        """Mémorise une liste de réponses à rejouer dans l'ordre."""
        self.script, self.calls = list(script), []

    def chat(self, messages, tools=None):
        """Renvoie la prochaine réponse simulée et garde les messages pour inspection."""
        self.calls.append(messages)
        step = self.script.pop(0)
        if isinstance(step, str):
            return SimpleNamespace(content=step, tool_calls=None)
        calls = [SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=n, arguments=json.dumps(a)))
                 for i, (n, a) in enumerate(step)]
        return SimpleNamespace(content=None, tool_calls=calls)


@pytest.fixture(scope="session")
def store():
    """Construit une fois un index de test sur les contrats fictifs du dépôt."""
    s = VectorStore(HashEmbedder())
    s.build(load_documents(settings.data_dir))
    return s


@pytest.fixture
def client_with(store):
    """Fournit un client HTTP FastAPI avec un LLM scripté pour chaque scénario."""
    def make(script):
        main.state.clear()
        main.state.update(store=store, llm=ScriptedLLM(script))
        return TestClient(main.app)
    return make
"""Doubles de test et fixtures partagées par les tests du backend.

Ils remplacent le modèle et les embeddings coûteux par des versions prévisibles,
afin de tester la logique de l'application sans clé API ni téléchargement.
"""
