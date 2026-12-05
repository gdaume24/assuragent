"""Parcours RAG simple : chercher d'abord, rédiger ensuite à partir des extraits.

Contrairement au mode Agent, ce module fait une seule recherche et ne donne aucun
outil de calcul au modèle. Il renvoie le texte généré et les extraits retrouvés.
"""
from .llm import LLM
from .prompts import SYSTEM_RAG
from .store import VectorStore


def answer(question: str, store: VectorStore, llm: LLM, k: int = 4, doc: str | None = None) -> dict:
    """Répond à une question avec les `k` meilleurs extraits du contrat choisi.

    Les numéros entre crochets dans le contexte correspondent aux sources
    renvoyées à l'interface. `doc=None` autorise la recherche dans tous les contrats.
    """
    hits = store.search(question, k=k, doc=doc)
    context = "\n\n".join(f"[{i}] ({c.citation()})\n{c.text}" for i, (c, _) in enumerate(hits, 1))
    msg = llm.chat([
        {"role": "system", "content": SYSTEM_RAG},
        {"role": "user", "content": f"Extraits du contrat :\n{context}\n\nQuestion : {question}"},
    ])
    return {
        "answer": msg.content,
        "sources": [{"n": i, "citation": c.citation(), "text": c.text, "score": round(s, 3)}
                    for i, (c, s) in enumerate(hits, 1)],
    }
