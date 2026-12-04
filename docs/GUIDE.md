# Guide du projet AssurAgent, expliqué simplement

Ce guide sert à **comprendre** le projet et à **savoir le défendre en entretien**. Lis-le une fois en entier, puis relis la partie 5 (questions d'entretien) avant chaque rendez-vous.

---

## 1. Le projet en 30 secondes

Un assuré pose une question en français : « On m'a cambriolé, 4 000 € volés, combien je touche ? »

AssurAgent :
1. **cherche** dans le contrat les articles qui parlent de vol (garantie, franchise, plafond, délai) ;
2. **calcule** l'indemnité avec une vraie fonction Python (pas « de tête ») ;
3. **répond** en citant les articles utilisés.

**Le message à retenir** : un LLM seul invente parfois des chiffres. Ici, il est encadré : il ne répond qu'à partir du contrat, et les calculs sont faits par du code testé.

---

## 2. Le vocabulaire, du plus simple au plus avancé

### LLM (Large Language Model)
Un modèle qui génère du texte : ChatGPT, Claude, Llama… Ici on utilise **GPT-OSS 120B** (modèle open source publié par OpenAI), hébergé gratuitement par **Groq**. Le LLM sait bien écrire et raisonner, mais il **ne connaît pas notre contrat**. Il faut donc lui donner les bons extraits.

### Chunk (morceau)
On ne donne pas tout le contrat au LLM : on le découpe en morceaux, les **chunks**. Ici, **un chunk = un article** du contrat (« Article 5 — Vol et vandalisme »). C'est logique, car un article parle d'un seul sujet.
→ code : `backend/app/ingest.py`

### Embedding (vecteur)
C'est **le mot qui fait peur, mais l'idée est simple.**
Un embedding transforme un texte en **liste de nombres** (ici 384 nombres), qu'on appelle un **vecteur**. Ces nombres résument **le sens** du texte.
Deux textes qui veulent dire la même chose ont des vecteurs proches, même s'ils n'ont aucun mot en commun :
- « on m'a cambriolé » ≈ « vol avec effraction » → vecteurs proches
- « on m'a cambriolé » vs « pare-brise fissuré » → vecteurs éloignés

Le **modèle d'embeddings** est un petit réseau de neurones spécialisé là-dedans (ici `paraphrase-multilingual-MiniLM`, 220 Mo, qui comprend le français). Il tourne **sur ta machine**, gratuitement. C'est lui qui se télécharge au premier lancement.

**Analogie** : chaque texte reçoit des coordonnées GPS dans une « carte du sens ». Pour chercher, on regarde quels articles sont les plus près de la question sur cette carte.

### Similarité cosinus
La mesure de « proximité » entre deux vecteurs : 1 = même sens, 0 = rien à voir. On calcule la similarité entre la question et chaque article, puis on garde les meilleurs.
→ code : `backend/app/store.py`, méthode `search`

### Recherche sémantique (dense)
La recherche par le **sens**, grâce aux embeddings. Point fort : elle comprend les reformulations. Point faible : elle peut rater un terme technique précis.

### BM25 (recherche lexicale)
La recherche par **mots-clés**, l'algorithme classique des moteurs de recherche (Elasticsearch l'utilise). Il donne un bon score à un article qui contient les mots de la question, surtout les mots rares (« pare-brise » compte plus que « contrat »). Point fort : précis sur les termes exacts. Point faible : « cambriolage » ne trouvera pas « vol ».

### Recherche hybride + RRF
On lance **les deux recherches** et on fusionne les classements avec la **Reciprocal Rank Fusion (RRF)** : un article bien classé dans les deux listes remonte en tête. On combine ainsi le meilleur des deux mondes.
→ code : `store.py`, fonction `_rrf`

### RAG (Retrieval-Augmented Generation)
« Génération augmentée par la recherche ». C'est **la technique centrale** :
1. **Retrieval** : on cherche les articles pertinents (recherche hybride) ;
2. **Augmented** : on les colle dans le message envoyé au LLM ;
3. **Generation** : le LLM rédige la réponse **à partir de ces extraits uniquement**, en les citant [1], [2]…

C'est la manière standard de faire parler un LLM sur des documents d'entreprise **sans le ré-entraîner**.
→ code : `backend/app/rag.py`, endpoint `/ask`

### Prompt système
Les consignes permanentes données au LLM : « réponds uniquement à partir des extraits », « cite tes sources », « si tu ne sais pas, dis-le ».
→ code : `backend/app/prompts.py`

### Agent
Un LLM qui ne se contente pas de répondre : il **décide des actions à faire**, les exécute grâce à des **outils**, regarde les résultats, puis continue jusqu'à pouvoir répondre. C'est une boucle :

```
question → le LLM choisit un outil → on exécute l'outil → on lui renvoie le résultat → il choisit un autre outil… → réponse finale
```

### Outils (tools) et function calling
Les outils sont de **simples fonctions Python**. On les décrit au LLM (nom, rôle, paramètres) au format JSON. Le LLM répond alors : « appelle `calculate_indemnity` avec damage_amount=4000, deductible=300 ». Notre code exécute la fonction et lui renvoie le résultat. Ce mécanisme s'appelle le **function calling**.

Nos 3 outils (`backend/app/tools.py`) :
| Outil | Rôle |
|---|---|
| `search_contracts` | recherche hybride dans les contrats |
| `calculate_indemnity` | dommage → moins la vétusté → moins la franchise → limité au plafond |
| `check_claim_deadline` | date limite de déclaration en jours ouvrés (sans les week-ends) |

**Pourquoi des outils pour les calculs ?** Parce qu'un LLM peut se tromper en arithmétique. Une fonction testée, non.

### Trace de l'agent
La liste des outils appelés, avec leurs arguments et leurs résultats. On la renvoie à l'interface, qui l'affiche (« Raisonnement de l'agent »). C'est de la **transparence** : on peut vérifier comment l'agent est arrivé à sa réponse.

### API compatible OpenAI
OpenAI a imposé un format standard d'API. Groq, Gemini, Mistral et Ollama l'acceptent. Notre code utilise ce format, donc **changer de fournisseur LLM = changer 2 lignes dans `.env`**. Pas de dépendance à un seul fournisseur.

### Ollama
Un outil pour faire tourner un LLM **sur sa propre machine**, sans internet. C'est utile pour des données confidentielles, un argument fort en assurance ou en santé.

### Évaluation (hit@k, MRR)
On a écrit 14 questions avec, pour chacune, l'article qu'on **devrait** trouver (`backend/eval/questions.json`). Puis on mesure :
- **hit@1** : % de questions où le bon article arrive **en premier** ;
- **hit@3** : % où il est **dans les 3 premiers** ;
- **MRR** : moyenne de 1/rang (1 si premier, 0,5 si deuxième…).

Ça permet de **prouver avec des chiffres** que la recherche hybride fait mieux que BM25 seul. Un recruteur IA adore voir ça.

### FastAPI
Le framework Python qui expose le backend sous forme d'**API web** (des URLs qu'on appelle en HTTP). Il génère automatiquement une doc interactive (**Swagger**) sur `/docs`.

| Endpoint | Rôle |
|---|---|
| `GET /health` | l'API est-elle vivante ? quel mode de recherche ? |
| `POST /search` | recherche seule, sans LLM (pratique pour déboguer) |
| `POST /ask` | RAG simple : une recherche, une réponse |
| `POST /agent` | agent avec outils |

### Pydantic
Valide automatiquement les données reçues : une question de moins de 3 caractères ou un contrat inconnu est refusé (erreur 422).

### Angular
Le framework front-end (TypeScript) de l'interface de chat. Il appelle l'API via `/api/...`.

### Docker / docker compose
Docker emballe chaque partie (backend, frontend) dans un **conteneur** qui contient tout ce qu'il faut pour tourner. `docker compose up` lance les deux d'un coup. N'importe qui peut lancer le projet avec une seule commande.

### nginx
Le serveur web qui sert l'interface Angular et **redirige `/api/` vers le backend**.

### Tests (pytest) et LLM factice
Les tests vérifient les calculs, le découpage, la recherche et l'API. Astuce importante : on utilise un **faux LLM** qui rejoue des réponses écrites à l'avance. Les tests sont donc rapides, gratuits et reproductibles, sans appel réseau.

### CI (GitHub Actions)
À chaque `git push`, GitHub relance automatiquement les tests et le build Angular. Le badge vert prouve que le projet fonctionne.

---

## 3. Le parcours d'une question, de bout en bout

Question : *« On m'a cambriolé pendant mes vacances, 4 000 € volés. Combien je touche ? »* (mode Agent)

1. **Angular** envoie `POST /api/agent` avec la question.
2. **nginx** transmet au backend **FastAPI**.
3. **Pydantic** valide la question.
4. **L'agent** envoie au LLM : le prompt système + la question + la description des 3 outils.
5. Le LLM répond : « appelle `search_contracts("vol cambriolage franchise", "habitation")` ».
6. Notre code lance la **recherche hybride** : embeddings + BM25, fusion RRF. Il renvoie l'Article 5 (Vol : franchise 300 €, plafond 10 000 €, absence de plus de 90 jours = pas de garantie).
7. Le LLM lit le résultat et demande : `calculate_indemnity(4000, deductible=300, ceiling=10000)`.
8. La fonction Python renvoie : **indemnité 3 700 €**.
9. Le LLM peut aussi appeler `check_claim_deadline` pour le délai de 2 jours ouvrés.
10. Le LLM rédige la réponse finale, avec ses sources.
11. L'API renvoie : réponse + trace + sources. **Angular** affiche le tout.

---

## 4. Qui fait quoi dans le code

```
backend/
  app/
    config.py     réglages (fournisseur LLM, modèle, mode de recherche) lus depuis .env
    ingest.py     lecture des contrats (.md, .pdf) et découpage par article
    store.py      index de recherche : embeddings, BM25, fusion RRF
    llm.py        client LLM (format OpenAI, donc fournisseur interchangeable)
    prompts.py    consignes données au LLM
    rag.py        RAG simple (/ask)
    tools.py      les 3 outils de l'agent et leur description JSON
    agent.py      la boucle de l'agent (/agent)
    main.py       l'API FastAPI : endpoints, validation, gestion d'erreurs
  data/contracts/ les contrats fictifs (habitation, auto)
  eval/           questions de test et calcul des métriques
  tests/          tests automatiques (avec faux LLM et faux embeddings)
frontend/src/app/ l'interface Angular (chat, sources, trace de l'agent)
docker-compose.yml  lance backend + frontend
.github/workflows/  la CI
```

---

## 5. Questions d'entretien probables (et comment répondre)

**« Présentez-moi ce projet. »**
> C'est un assistant qui explique des contrats d'assurance. Il utilise du RAG pour retrouver les bonnes clauses et un agent qui appelle des outils pour calculer l'indemnité et les délais. Mon objectif était la fiabilité : réponses sourcées, calculs faits par du code testé, et une évaluation chiffrée de la recherche.

**« Pourquoi du RAG et pas du fine-tuning ? »**
> Le fine-tuning apprend un style ou une tâche, pas des faits fiables, et il faut le refaire à chaque changement de contrat. Avec le RAG, on met à jour les documents sans ré-entraîner, et chaque réponse est traçable jusqu'à sa source.

**« Pourquoi une recherche hybride ? »**
> Les embeddings comprennent les reformulations (« cambriolage » ≈ « vol »), BM25 est précis sur les termes métier (« pare-brise », « franchise »). Les deux se complètent, et je les fusionne avec RRF, qui ne demande pas de calibrer les scores.

**« Comment évitez-vous les hallucinations ? »**
> Trois niveaux : le prompt oblige à répondre seulement depuis les extraits et à citer ; les calculs passent par des outils déterministes ; et l'interface montre les sources et la trace, donc l'utilisateur peut vérifier.

**« Pourquoi ne pas avoir utilisé LangChain ? »**
> Pour un agent à 3 outils, la boucle fait 60 lignes. L'écrire moi-même me donne une trace complète, des tests simples avec un faux LLM et aucune dépendance lourde. Je connais LangChain et LangGraph, et je les utiliserais pour un graphe d'agents plus complexe.
*(Honnêteté : si tu ne les as pas pratiqués, dis « je les connais de principe ».)*

**« Comment mesurez-vous la qualité ? »**
> J'ai un jeu de 14 questions annotées avec l'article attendu, et je mesure hit@1, hit@3 et MRR pour chaque mode de recherche. L'étape suivante serait d'évaluer la fidélité des réponses générées, avec un LLM-juge par exemple.

**« Comment passer en production chez un assureur ? »**
> Remplacer l'index NumPy par une base vectorielle (pgvector, que l'interface permet de brancher facilement). Utiliser un LLM hébergé en interne ou un modèle souverain (Mistral) pour la confidentialité. Ajouter authentification, logs, suivi des coûts et de la latence. Et faire valider les réponses par des experts métier avant de les montrer à des clients.

**« Quelles limites ? »**
> Les contrats sont fictifs et courts. Les PDF réels avec des tableaux demandent un meilleur parsing. Et l'agent ne connaît pas encore les conditions particulières de l'assuré (sa formule, ses options).

**« Quel lien avec votre parcours ? »**
> Au CHU de Caen, j'extrayais des informations de comptes rendus médicaux non structurés : c'est le même problème, faire parler des documents de façon fiable. Les LLM me permettent aujourd'hui de le faire beaucoup plus vite, et mon socle full-stack (Java, Angular) me permet de livrer une vraie application, pas juste un notebook.

---

## 6. Pour aller plus loin (et le maîtriser vraiment)

1. Lance le projet, puis va sur `http://localhost:8080/api/docs` et teste `/search` : regarde les scores.
2. Lance `python -m eval.run_eval bm25` puis `python -m eval.run_eval hybrid`, et compare les scores.
3. Lis `agent.py` ligne par ligne : c'est le cœur du projet, et il est court.
4. Ajoute un PDF de vraies conditions générales dans `data/contracts/`, supprime `data/index.npz`, relance, et pose une question dessus.
