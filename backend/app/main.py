"""Démarrage de l'application web et définition de l'API HTTP.

Ce fichier est la porte d'entrée du backend : au démarrage il prépare l'index et
le client LLM ; les routes valident les requêtes puis délèguent le travail à
`rag.py`, `agent.py` ou `store.py`.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAIError
from pydantic import BaseModel, Field

from .agent import run_agent
from .config import settings
from .ingest import load_documents
from .llm import OpenAICompatibleLLM
from .rag import answer
from .store import FastEmbedder, VectorStore

state: dict = {}
log = logging.getLogger("uvicorn.error")


def build_store() -> VectorStore:
    """Construit ou recharge l'index de recherche utilisé par toutes les requêtes.

    BM25 fonctionne sans modèle téléchargé. En mode dense/hybride, les vecteurs
    sont chargés du disque s'ils existent, sinon calculés à partir des contrats.
    Si le modèle d'embedding échoue au démarrage, le service reste utilisable en BM25.
    """
    if settings.search_mode == "bm25":  # mode sans modèle à télécharger
        store = VectorStore(None)
        store.build(load_documents(settings.data_dir))
        return store
    try:
        embedder = FastEmbedder(settings.embed_model)
    except Exception as exc:  # réseau lent ou bloqué : on dégrade proprement vers BM25
        log.warning("Modèle d'embeddings indisponible (%s) : repli sur la recherche BM25.", exc)
        store = VectorStore(None)
        store.build(load_documents(settings.data_dir))
        return store
    store = VectorStore(embedder, mode=settings.search_mode)
    if settings.index_path.exists():
        store.load(settings.index_path)
    else:
        store.build(load_documents(settings.data_dir))
        store.save(settings.index_path)
    return store


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Prépare les dépendances partagées avant d'accepter des requêtes HTTP."""
    state.setdefault("store", build_store())
    state.setdefault("llm", OpenAICompatibleLLM(settings))
    if not settings.llm_api_key:
        log.warning("LLM_API_KEY est vide : renseignez-la dans backend/.env puis relancez.")
    log.info("LLM : %s via %s", settings.llm_model, settings.llm_base_url)
    yield


def _llm_error(exc: OpenAIError) -> HTTPException:
    """Traduit une erreur du fournisseur en erreur HTTP lisible par le client."""
    log.error("Appel LLM en échec : %s: %s", exc.__class__.__name__, exc)
    hints = {"AuthenticationError": "clé API invalide ou absente (LLM_API_KEY dans backend/.env)",
             "NotFoundError": "modèle inconnu chez ce fournisseur (LLM_MODEL)",
             "RateLimitError": "quota gratuit atteint, réessayez dans une minute",
             "APIConnectionError": "fournisseur LLM injoignable (réseau ou LLM_BASE_URL)"}
    return HTTPException(502, f"Erreur du fournisseur LLM : {hints.get(exc.__class__.__name__, exc.__class__.__name__)}")


app = FastAPI(title="AssurAgent API", version="1.0.0", lifespan=lifespan, root_path=settings.root_path,
              description="RAG et agent à outils pour expliquer des contrats d'assurance.")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                   allow_methods=["*"], allow_headers=["*"])


class Turn(BaseModel):
    """Un message précédent accepté dans l'historique de conversation."""
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=4000)


class Question(BaseModel):
    """Corps commun des requêtes de recherche, RAG et Agent, validé par FastAPI."""
    question: str = Field(min_length=3, max_length=1000)
    contract: str | None = Field(default=None, pattern="^(habitation|auto)$")
    history: list[Turn] = Field(default_factory=list, max_length=10)


@app.get("/health")
def health():
    """Sonde de santé : indique si l'index est chargé et combien il contient."""
    store = state["store"]
    return {"status": "ok", "search_mode": store.mode, "chunks": len(store.chunks),
            "documents": store.documents}


@app.get("/documents")
def documents():
    """Liste les identifiants des contrats présents dans l'index chargé."""
    return {"documents": state["store"].documents}


@app.post("/search")
def search(q: Question):
    """Expose les résultats bruts de recherche pour inspection ou débogage."""
    return [{"citation": c.citation(), "score": round(s, 3), "text": c.text}
            for c, s in state["store"].search(q.question, k=settings.top_k, doc=q.contract)]


@app.post("/ask")
def ask(q: Question):
    """Mode RAG direct : une recherche, une génération, puis les sources."""
    try:
        return answer(q.question, state["store"], state["llm"], k=settings.top_k, doc=q.contract)
    except OpenAIError as exc:
        raise _llm_error(exc) from exc


@app.post("/agent")
def agent(q: Question):
    """Mode agent : laisse le modèle enchaîner recherche et outils déterministes."""
    try:
        return run_agent(q.question, state["store"], state["llm"], settings.agent_max_steps,
                         history=[t.model_dump() for t in q.history])
    except OpenAIError as exc:
        raise _llm_error(exc) from exc
