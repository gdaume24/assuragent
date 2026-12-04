"""Configuration centralisée, surchargeable par variables d'environnement ou .env."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    # Tout fournisseur compatible OpenAI : Groq (gratuit), Gemini, Mistral, Ollama (local)...
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str = ""
    llm_model: str = "llama-3.3-70b-versatile"
    llm_temperature: float = 0.1

    embed_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    search_mode: str = "hybrid"  # hybrid, dense ou bm25
    data_dir: Path = BASE_DIR / "data" / "contracts"
    index_path: Path = BASE_DIR / "data" / "index.npz"
    top_k: int = 4
    agent_max_steps: int = 6
    root_path: str = ""  # "/api" derrière nginx, pour que Swagger fonctionne
    cors_origins: list[str] = ["http://localhost:4200"]


settings = Settings()
