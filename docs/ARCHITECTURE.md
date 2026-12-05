# Architecture d'AssurAgent

Ce document complète le [README](../README.md) : il suit une requête de bout en bout, puis décrit le rôle de chaque module.

## Parcours d'une requête (mode Agent)

Question : *« On m'a cambriolé pendant mes vacances, 4 000 € volés. Combien je touche ? »*

```
Angular ──POST /api/agent──▶ nginx ──▶ FastAPI (validation Pydantic)
                                          │
                                          ▼
                              Boucle de l'agent  ◀──▶  LLM (API compatible OpenAI)
                                          │
                     ┌────────────────────┼─────────────────────┐
                     ▼                    ▼                     ▼
             search_contracts     calculate_indemnity   check_claim_deadline
          (recherche hybride :     (calcul déterministe   (délai de
           embeddings + BM25,       en Python)             déclaration)
           fusion RRF)
```

1. Le front **Angular** envoie `POST /api/agent` ; **nginx** relaie vers **FastAPI**, qui valide l'entrée avec **Pydantic**.
2. L'agent transmet au LLM le prompt système, la question et la description JSON des trois outils (*function calling*).
3. Le LLM demande `search_contracts("vol cambriolage franchise", "habitation")`. La recherche hybride renvoie l'article pertinent (vol : franchise 300 €, plafond 10 000 €).
4. Le LLM demande `calculate_indemnity(4000, deductible=300, ceiling=10000)` ; le calcul est fait en Python, pas par le modèle : **3 700 €**.
5. Il peut aussi appeler `check_claim_deadline` (délai de déclaration de 2 jours ouvrés).
6. Le LLM rédige la réponse finale. L'API renvoie la réponse, les sources citées et la **trace** des appels d'outils, que l'interface affiche.

Principe directeur : le LLM orchestre et rédige, mais les faits viennent des contrats (RAG) et les chiffres viennent du code (outils déterministes).

## Organisation du code

```
backend/
  app/
    config.py     réglages (fournisseur LLM, modèle, mode de recherche) lus depuis .env
    ingest.py     lecture des contrats (.md, .pdf) et découpage par article
    store.py      index de recherche : embeddings, BM25, fusion RRF
    llm.py        client LLM au format OpenAI (fournisseur interchangeable)
    prompts.py    prompts système
    rag.py        RAG simple (endpoint /ask)
    tools.py      les trois outils de l'agent et leur schéma JSON
    agent.py      boucle de l'agent (endpoint /agent)
    main.py       API FastAPI : endpoints, validation, gestion d'erreurs
  data/contracts/ contrats fictifs (habitation, auto)
  eval/           jeu de questions et métriques de recherche (hit@k, MRR)
  tests/          tests pytest (LLM et embeddings factices, sans réseau)
frontend/src/app/ interface Angular (chat, sources, trace de l'agent)
docker-compose.yml  lance backend + frontend
.github/workflows/  CI (tests) et publication des images
```
