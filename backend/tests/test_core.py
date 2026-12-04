from datetime import date

from app.agent import run_agent
from app.ingest import chunk_markdown
from app.tools import calculate_indemnity, check_claim_deadline

from .conftest import ScriptedLLM


def test_chunking_by_article():
    md = "# Contrat X\n\n## Article 1 — A\ntexte a\n\n## Article 2 — B\ntexte b"
    chunks = chunk_markdown("x", md)
    assert [c.section for c in chunks] == ["Article 1 — A", "Article 2 — B"]
    assert chunks[0].text.startswith("Contrat X")


def test_indemnity_order_depreciation_deductible_ceiling():
    r = calculate_indemnity(20000, deductible=300, ceiling=10000, depreciation_pct=10)
    assert r["apres_vetuste"] == 18000
    assert r["apres_franchise"] == 17700
    assert r["indemnite_estimee"] == 10000
    assert r["reste_a_charge"] == 10000


def test_indemnity_never_negative():
    assert calculate_indemnity(100, deductible=150)["indemnite_estimee"] == 0


def test_deadline_business_days_skips_weekend():
    # Vendredi 4 décembre 2026 + 2 jours ouvrés = mardi 8 décembre
    r = check_claim_deadline("2026-12-04", 2, today=date(2026, 12, 7))
    assert r["date_limite"] == "2026-12-08" and r["dans_les_temps"]


def test_deadline_calendar_days_for_48_hours():
    # Vol découvert jeudi 3 décembre : plainte sous 48 h -> 5 décembre ; déclaration 2 jours ouvrés -> lundi 7
    assert check_claim_deadline("2026-12-03", 2, business_days=False)["date_limite"] == "2026-12-05"
    assert check_claim_deadline("2026-12-03", 2, business_days=True)["date_limite"] == "2026-12-07"


def test_retrieval_finds_theft_clause(store):
    top = store.search("franchise en cas de vol avec effraction dans mon logement", k=1, doc="habitation")
    assert "Vol" in top[0][0].section


def test_agent_uses_tools_then_answers(store):
    llm = ScriptedLLM([
        [("search_contracts", {"query": "vol franchise", "contract": "habitation"})],
        [("calculate_indemnity", {"damage_amount": 2000, "deductible": 300, "ceiling": 10000})],
        "Couvert : indemnité estimée 1 700 €.",
    ])
    out = run_agent("On m'a volé 2000 €", store, llm)
    assert [s["tool"] for s in out["steps"]] == ["search_contracts", "calculate_indemnity"]
    assert out["steps"][1]["result"]["indemnite_estimee"] == 1700
    assert out["sources"] and out["answer"].startswith("Couvert")


def test_agent_survives_bad_tool_arguments(store):
    llm = ScriptedLLM([[("calculate_indemnity", {"wrong": 1})], "ok"])
    out = run_agent("test", store, llm)
    assert "error" in out["steps"][0]["result"] and out["answer"] == "ok"
