# Guide de lecture d'AssurAgent

## L'histoire en une minute

Imagine un petit bureau de courtage. La personne à l'accueil (Angular) prend la
question. L'archiviste (recherche RAG) retrouve les clauses. Le gestionnaire
(agent) choisit éventuellement des outils. La calculatrice (Python) fait les
opérations. Enfin, le rédacteur (LLM) formule la réponse.

```text
Navigateur
   │ question + contrat + historique
   ▼
FastAPI (main.py) ──┬── /ask ──► recherche ► LLM ► réponse + extraits
                    └── /agent ► LLM ⇄ outils ► réponse + trace
                                      │
                    ┌─────────────────┼─────────────────┐
                    ▼                 ▼                 ▼
                 recherche         indemnité          échéance
                 store.py          tools.py           tools.py
                    ▲
                    │ index construit au démarrage
             ingest.py + contrats
```

## Le trajet d'une question

1. `frontend/src/app/app.ts` garde les messages et choisit le mode Agent ou RAG simple.
2. `api.service.ts` envoie du JSON à `/api/agent` ou `/api/ask`.
3. `backend/app/main.py` valide la requête et transmet au bon parcours.
4. En RAG simple, `rag.py` demande les meilleurs extraits à `store.py`, puis demande
   au LLM de répondre à partir de ceux-ci.
5. En mode Agent, `agent.py` fait une boucle : le LLM demande un outil, Python
   l'exécute, puis le résultat est renvoyé au LLM. La boucle s'arrête sur une
   réponse finale ou après `agent_max_steps` tours.
6. La réponse et les sources/traces reviennent à l'interface, qui les affiche.

## Comment la recherche fonctionne

`ingest.py` transforme chaque article Markdown en morceau de texte (chunk). Au
démarrage, `store.py` prépare deux façons de retrouver un morceau :

- BM25 repère les mots exacts, par exemple « franchise ».
- Les embeddings rapprochent les idées formulées différemment, par exemple
  « cambriolage » et une clause parlant de « vol avec effraction ».
- RRF fusionne leurs rangs. Le score final est un rang de recherche, pas une
  probabilité que la réponse soit vraie.

Le mode `/ask` fournit des sources numérotées. Le mode `/agent` expose plutôt les
citations et la trace des outils. Dans les deux cas, retrouver une clause ne
prouve pas à lui seul que le LLM l'a interprétée correctement.

## Les fichiers à ouvrir, dans cet ordre

1. `backend/app/main.py` : entrée HTTP, validation et démarrage.
2. `backend/app/ingest.py` : comment les contrats deviennent des morceaux.
3. `backend/app/store.py` : comment ces morceaux sont recherchés.
4. `backend/app/agent.py`, puis `backend/app/tools.py` : boucle et opérations.
5. `backend/app/rag.py` et `backend/app/prompts.py` : réponse simple et consignes.
6. `frontend/src/app/app.ts`, `app.html`, `api.service.ts` : interface et appels.
7. `backend/tests/` : exemples exécutables des comportements attendus.

## Revue : points à garder en tête

- **Le montant calculé dépend des paramètres fournis par le modèle.**
  `calculate_indemnity` calcule correctement l'arithmétique, mais l'agent choisit
  la franchise, le plafond et la vétusté à partir du texte retrouvé. Une erreur
  d'interprétation peut donc produire un chiffre précis mais faux. Pour une
  application réelle, extraire/valider ces paramètres à partir d'une clause
  structurée et afficher les hypothèses avec le montant.
- **Le calcul du délai traite les jours ouvrés comme lundi-vendredi.**
  `check_claim_deadline` ne connaît ni les jours fériés ni les règles particulières
  du contrat. Il donne une date calendaire utile pour la démo, pas une échéance
  juridique garantie.
- **L'index sauvegardé ne vérifie pas si les documents ou le modèle ont changé.**
  Si `index.npz` existe, `main.py` le charge tel quel. Après modification d'un
  contrat ou du modèle d'embedding, il peut être périmé ; il faut le reconstruire.
- **Les erreurs d'arguments d'outils ne couvrent pas tous les cas.**
  `agent.py` rattrape `TypeError` et `ValueError`, mais un nom d'outil inventé
  retourne une erreur métier, et des valeurs absurdes (pourcentage négatif,
  dommages négatifs) ne sont pas validées par `tools.py`.
- **L'historique est borné en nombre de tours, mais pas par taille totale.**
  Chaque message accepte jusqu'à 4 000 caractères et dix messages sont permis.
  Cela borne déjà la requête, mais l'API peut encore envoyer un contexte assez
  long au fournisseur LLM.
- **La recherche dense/hybride suppose que les embeddings existent.**
  Le démarrage retombe sur BM25 si le modèle ne peut pas être créé ; c'est robuste,
  mais la configuration affichée doit être interprétée comme le mode effectif.

## Petit lexique

- **RAG** : chercher des passages pertinents, puis les donner au modèle comme
  contexte avant de rédiger.
- **Chunk** : morceau indexable d'un document, ici généralement un article.
- **Embedding** : suite de nombres qui représente le sens approximatif d'un texte.
- **BM25** : score de recherche basé sur les mots présents et leur fréquence.
- **Function calling** : le modèle demande à l'application d'exécuter un outil ;
  le code de l'application garde la main sur l'exécution réelle.
