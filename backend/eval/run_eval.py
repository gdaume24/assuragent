"""Petit banc d'essai qui mesure si la recherche retrouve la clause attendue.

Métriques : hit@1, hit@3 (la clause attendue est dans les k premiers résultats) et MRR.
Lancement : python -m eval.run_eval [hybrid|dense|bm25]  (depuis backend/)
"""
import json
import sys
from pathlib import Path

from app.config import settings
from app.ingest import load_documents
from app.store import FastEmbedder, VectorStore


def main(mode: str = "hybrid", k: int = 3) -> dict:
    """Évalue chaque question et affiche hit@1, hit@k et le rang réciproque moyen.

    Ce score vérifie le retrieval (la sélection des passages), pas la qualité de
    la réponse générée par le LLM. Les embeddings sont nécessaires sauf en BM25.
    """
    questions = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))
    embedder = None if mode == "bm25" else FastEmbedder(settings.embed_model)
    store = VectorStore(embedder, mode=mode)
    store.build(load_documents(settings.data_dir))
    hit1 = hitk = rr = 0.0
    for item in questions:
        results = store.search(item["q"], k=10)
        ranks = [i for i, (c, _) in enumerate(results, 1)
                 if c.doc == item["doc"] and c.section.startswith(item["section"] + " ")]
        rank = ranks[0] if ranks else None
        hit1 += rank == 1
        hitk += rank is not None and rank <= k
        rr += 1 / rank if rank else 0
        mark = "OK " if rank == 1 else f"#{rank}" if rank else "MISS"
        print(f"{mark:5} {item['q']}  ->  {results[0][0].citation()}")
    n = len(questions)
    scores = {"hit@1": round(hit1 / n, 2), f"hit@{k}": round(hitk / n, 2), "mrr": round(rr / n, 2)}
    print(mode, scores)
    return scores


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "hybrid")
