"""Réglages de l'application et valeurs par défaut.

Pydantic Settings lit les variables d'environnement et `backend/.env`, puis
convertit leurs valeurs vers les bons types. Ainsi `TOP_K=4` devient un entier,
et les modules importent tous le même objet `settings`.
"""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Options regroupées : fournisseur IA, index, recherche et serveur HTTP."""
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    # Tout fournisseur compatible OpenAI : Groq (gratuit), Gemini, Mistral, Ollama (local)...
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str = ""
    llm_model: str = "openai/gpt-oss-120b"
    llm_temperature: float = 0.1

    embed_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    search_mode: str = "hybrid"  # hybrid, dense ou bm25
    data_dir: Path = BASE_DIR / "data" / "contracts"
    index_path: Path = BASE_DIR / "data" / "index.npz"
    top_k: int = 4
    agent_max_steps: int = 6
    root_path: str = ""  # "/api" derrière nginx, pour que Swagger fonctionne
    cors_origins: list[str] = ["http://localhost:4200"]


# Instance partagée par l'application ; les tests peuvent remplacer ses champs.
settings = Settings()
