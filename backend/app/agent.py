"""Agent à appel d'outils (boucle ReAct via function calling), sans framework.

Écrit à la main plutôt qu'avec LangChain pour que chaque étape soit lisible et traçable :
la réponse expose la trace complète (outils appelés, arguments, résultats).
"""
import json
from datetime import date

from .llm import LLM
from .prompts import SYSTEM_AGENT
from .store import VectorStore
from .tools import TOOL_SCHEMAS, calculate_indemnity, check_claim_deadline, search_contracts


def _run_tool(name: str, args: dict, store: VectorStore):
    if name == "search_contracts":
        return search_contracts(store, **args)
    if name == "calculate_indemnity":
        return calculate_indemnity(**args)
    if name == "check_claim_deadline":
        return check_claim_deadline(**args)
    return {"error": f"outil inconnu : {name}"}


def run_agent(question: str, store: VectorStore, llm: LLM, max_steps: int = 6,
              history: list[dict] | None = None) -> dict:
    messages = [{"role": "system", "content": SYSTEM_AGENT.format(today=date.today().isoformat())},
                *(history or []), {"role": "user", "content": question}]
    trace, sources = [], []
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
