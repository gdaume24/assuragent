"""API FastAPI d'AssurAgent."""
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
    state.setdefault("store", build_store())
    state.setdefault("llm", OpenAICompatibleLLM(settings))
    yield


app = FastAPI(title="AssurAgent API", version="1.0.0", lifespan=lifespan, root_path=settings.root_path,
              description="RAG et agent à outils pour expliquer des contrats d'assurance.")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                   allow_methods=["*"], allow_headers=["*"])


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=4000)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    contract: str | None = Field(default=None, pattern="^(habitation|auto)$")
    history: list[Turn] = Field(default_factory=list, max_length=10)


@app.get("/health")
def health():
    store = state["store"]
    return {"status": "ok", "search_mode": store.mode, "chunks": len(store.chunks),
            "documents": store.documents}


@app.get("/documents")
def documents():
    return {"documents": state["store"].documents}


@app.post("/search")
def search(q: Question):
    return [{"citation": c.citation(), "score": round(s, 3), "text": c.text}
            for c, s in state["store"].search(q.question, k=settings.top_k, doc=q.contract)]


@app.post("/ask")
def ask(q: Question):
    try:
        return answer(q.question, state["store"], state["llm"], k=settings.top_k, doc=q.contract)
    except OpenAIError as exc:
        raise HTTPException(502, f"Erreur du fournisseur LLM : {exc.__class__.__name__}") from exc


@app.post("/agent")
def agent(q: Question):
    try:
        return run_agent(q.question, state["store"], state["llm"], settings.agent_max_steps,
                         history=[t.model_dump() for t in q.history])
    except OpenAIError as exc:
        raise HTTPException(502, f"Erreur du fournisseur LLM : {exc.__class__.__name__}") from exc
