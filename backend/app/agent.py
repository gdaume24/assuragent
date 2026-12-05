"""Orchestration du mode Agent, où le modèle peut demander des outils Python.

Le LLM ne lance jamais directement du code : il propose un nom d'outil et des
arguments, puis `_run_tool` applique une liste blanche. `run_agent` répète ce
dialogue jusqu'à obtenir une réponse finale ou atteindre la limite d'étapes.
La trace retournée permet à l'interface d'expliquer comment la réponse a été
préparée. C'est l'équivalent d'un gestionnaire qui consulte un dossier, appelle
une calculatrice, puis rédige un compte rendu.
"""
import json
from datetime import date

from .llm import LLM
from .prompts import SYSTEM_AGENT
from .store import VectorStore
from .tools import TOOL_SCHEMAS, calculate_indemnity, check_claim_deadline, search_contracts


def _run_tool(name: str, args: dict, store: VectorStore):
    """Exécute un outil autorisé et renvoie son résultat sous forme sérialisable.

    `name` et `args` viennent du LLM, donc on ne fait pas d'appel dynamique avec
    `eval` : chaque outil permis est explicitement associé à une fonction connue.
    """
    # Liste blanche : le modèle peut demander un outil, mais seul ce code l'exécute.
    if name == "search_contracts":
        return search_contracts(store, **args)
    if name == "calculate_indemnity":
        return calculate_indemnity(**args)
    if name == "check_claim_deadline":
        return check_claim_deadline(**args)
    return {"error": f"outil inconnu : {name}"}


def run_agent(question: str, store: VectorStore, llm: LLM, max_steps: int = 6,
              history: list[dict] | None = None) -> dict:
    """Conduit une conversation agent et renvoie réponse, étapes et sources.

    À chaque tour, le modèle choisit soit de répondre, soit de demander un ou
    plusieurs outils. Les résultats d'outils sont ajoutés au fil de discussion.
    `history` contient les tours précédents (sans le prompt système). `max_steps`
    borne les échanges pour empêcher une boucle sans fin.
    """
    messages = [{"role": "system", "content": SYSTEM_AGENT.format(today=date.today().isoformat())},
                *(history or []), {"role": "user", "content": question}]
    trace, sources = [], []
    # Un tour LLM peut demander plusieurs outils ; leurs résultats repartent dans
    # la conversation afin que le modèle puisse ensuite rédiger une réponse.
    for _ in range(max_steps):
        msg = llm.chat(messages, tools=TOOL_SCHEMAS)
        if not msg.tool_calls:
            return {"answer": msg.content, "steps": trace, "sources": sorted(set(sources))}
        messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
                result = _run_tool(tc.function.name, args, store)
            except (TypeError, ValueError) as exc:  # arguments invalides : on le dit au modèle
                args, result = {}, {"error": str(exc)}
            if tc.function.name == "search_contracts" and isinstance(result, list):
                sources += [r["source"] for r in result]
            trace.append({"tool": tc.function.name, "args": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(result, ensure_ascii=False)})
    return {"answer": "Je n'ai pas pu conclure dans le nombre d'étapes autorisé.",
            "steps": trace, "sources": sorted(set(sources))}
