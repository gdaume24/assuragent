# AssurAgent : assistant IA qui explique les contrats d'assurance

Un assuré pose une question en langage courant (« on m'a cambriolé, combien vais-je toucher ? »).
AssurAgent retrouve les clauses du contrat, calcule l'indemnité, vérifie le délai de déclaration
et répond **en citant les articles**. Le modèle de langage raisonne, mais les montants et les dates sont calculés par du code testé.

`Python` · `FastAPI` · `RAG hybride (embeddings + BM25)` · `Agent à function calling` · `Angular` · `Docker` · `Pytest` · `GitHub Actions`

> Démo sur des conditions générales **fictives** rédigées pour le projet. Vous pouvez y déposer vos propres PDF.

![Démo](docs/demo.gif)

## Le problème métier

Un contrat d'assurance fait des dizaines de pages. Les questions des assurés sont répétitives (« suis-je couvert ? », « quelle franchise ? », « avant quand déclarer ? ») et coûtent du temps aux conseillers.
Un chatbot générique ne suffit pas, parce qu'il invente des montants. Il faut des réponses **sourcées, chiffrées et vérifiables**.

## Ce que montre le projet

| Besoin | Réponse technique |
|---|---|
| Retrouver la bonne clause, même formulée autrement | **Recherche hybride** : embeddings multilingues (sens) + BM25 (termes exacts), fusionnés par *Reciprocal Rank Fusion* |
| Ne jamais inventer | Prompt contraint au contexte, **citations obligatoires**, refus explicite si l'info est absente |
| Calculs justes | **Outils déterministes** appelés par l'agent : `calculate_indemnity` (vétusté → franchise → plafond), `check_claim_deadline` (jours ouvrés) |
| Transparence | L'API renvoie la **trace de l'agent** (outils appelés, arguments, résultats), affichée dans l'UI |
| Qualité mesurable | **Jeu d'évaluation** du retrieval (hit@1, hit@3, MRR) + 11 tests unitaires et d'API sans appel réseau |
| Coût zéro, pas de dépendance fournisseur | Client **compatible OpenAI** : Groq, Gemini, Mistral ou **Ollama en local** en changeant 2 variables. Embeddings locaux (ONNX/CPU) |

## Architecture

```mermaid
flowchart LR
    U[Angular UI] -->|/api| N[nginx]
    N --> A[FastAPI]
    A -->|/ask| R[RAG : recherche + génération sourcée]
    A -->|/agent| G[Agent : boucle function calling]
    G --> T1[search_contracts]
    G --> T2[calculate_indemnity]
    G --> T3[check_claim_deadline]
    R & T1 --> S[(Index hybride<br/>embeddings + BM25)]
    R & G --> L[LLM compatible OpenAI<br/>Groq / Gemini / Ollama]
    D[Conditions générales<br/>.md / .pdf] -->|découpage par article| S
```

Deux modes, pour comparer :
- **`/ask` (RAG simple)** : une recherche, une réponse. C'est rapide et prévisible.
- **`/agent`** : le modèle décide quelles recherches et quels calculs faire, en plusieurs étapes. Il est adapté aux questions composées (« suis-je couvert, combien, avant quand ? »).

## Choix techniques (et pourquoi)

- **Découpage par article** plutôt que par taille fixe : dans un contrat, l'article est l'unité de sens. Le titre du contrat est réinjecté dans chaque chunk pour lever les ambiguïtés (« vol » existe en habitation **et** en auto).
- **Recherche hybride** : les embeddings comprennent « cambriolage » ≈ « vol avec effraction ». BM25 capte les termes exacts (« pare-brise », « franchise »). La fusion RRF combine les deux sans calibrer leurs scores.
- **Agent écrit à la main, sans LangChain** : 60 lignes lisibles, chaque étape est traçable et testable avec un LLM factice.
- **Index NumPy** : une recherche exacte suffit pour quelques milliers de chunks. L'interface `VectorStore.search` permet de passer à pgvector ou Qdrant sans toucher au reste.

## Lancer le projet

**Prérequis** : une clé gratuite [Groq](https://console.groq.com), ou Ollama installé en local.

```bash
cp backend/.env.example backend/.env   # puis renseigner LLM_API_KEY
docker compose up --build              # UI sur http://localhost:8080
```

En développement :

```bash
cd backend && python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload          # Swagger sur http://localhost:8000/docs
pytest -q                              # tests (sans réseau)
python -m eval.run_eval hybrid         # évaluation du retrieval (hybrid | dense | bm25)

cd frontend && npm install && npx ng serve   # http://localhost:4200
```

## Évaluation

14 questions réalistes, formulées comme un assuré les écrirait, avec la clause attendue (`backend/eval/questions.json`).

| Mode | hit@1 | hit@3 | MRR |
|---|---|---|---|
| BM25 seul | 0.43 | 0.71 | 0.57 |
| Embeddings seuls | *à compléter* | | |
| **Hybride (RRF)** | *à compléter* | | |

BM25 seul échoue sur les reformulations (« mon chien a mordu un passant » → responsabilité civile). C'est précisément ce que la recherche sémantique corrige.

## Pistes d'évolution

- Ingestion de vrais PDF de conditions générales, avec gestion des tableaux de garanties.
- Re-ranking par cross-encoder, et évaluation de la fidélité des réponses (LLM-as-a-judge).
- Lecture des conditions particulières de l'assuré (formule, options) pour personnaliser la réponse.
- Streaming des réponses, observabilité (traces, coût, latence par requête).

---
📘 **Comprendre le projet et son vocabulaire** : [docs/GUIDE.md](docs/GUIDE.md)

Projet réalisé par **Geoffroy Daumer**, développeur Python / IA · [GitHub](https://github.com/gdaume24) · [LinkedIn](https://www.linkedin.com/in/geoffroy94)
