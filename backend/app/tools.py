"""Fonctions Python que l'agent peut appeler pour agir sur les contrats.

Principe : le LLM raisonne et choisit les outils, mais les calculs et les dates sont faits
par du code testé. C'est ce qui rend l'agent fiable sur des montants.
"""
from datetime import date, timedelta

from .store import VectorStore


def calculate_indemnity(damage_amount: float, deductible: float, ceiling: float | None = None,
                        depreciation_pct: float = 0.0) -> dict:
    """Estime l'indemnité dans l'ordre vétusté, franchise, plafond.

    Les nombres sont des paramètres d'entrée ; cette fonction ne les extrait pas
    du contrat. Le résultat détaille chaque étape pour rendre le calcul vérifiable.
    """
    # Ordre illustratif prévu par les contrats de démonstration : vétusté,
    # franchise, puis plafond. Les paramètres doivent venir de la clause applicable.
    after_dep = damage_amount * (1 - depreciation_pct / 100)
    after_deductible = max(0.0, after_dep - deductible)
    indemnity = min(after_deductible, ceiling) if ceiling is not None else after_deductible
    return {
        "dommage_declare": round(damage_amount, 2),
        "apres_vetuste": round(after_dep, 2),
        "apres_franchise": round(after_deductible, 2),
        "plafond": ceiling,
        "indemnite_estimee": round(indemnity, 2),
        "reste_a_charge": round(damage_amount - indemnity, 2),
    }


def check_claim_deadline(event_date: str, days_allowed: int, business_days: bool = True,
                         today: date | None = None) -> dict:
    """Ajoute un délai calendaire ou lundi-vendredi à la date de découverte.

    `today` est injectable pour rendre les tests reproductibles. Les jours fériés
    ne sont pas retirés du calendrier dans cette version.
    """
    start, today = date.fromisoformat(event_date), today or date.today()
    deadline, remaining = start, days_allowed
    # Le jour de découverte n'est pas compté : on commence au jour suivant.
    while remaining > 0:
        deadline += timedelta(days=1)
        if not business_days or deadline.weekday() < 5:
            remaining -= 1
    return {"date_limite": deadline.isoformat(), "dans_les_temps": today <= deadline,
            "jours_restants": (deadline - today).days}


def search_contracts(store: VectorStore, query: str, contract: str | None = None, k: int = 3) -> list[dict]:
    """Recherche des passages et renvoie seulement leur citation et leur texte."""
    return [{"source": c.citation(), "extrait": c.text} for c, _ in store.search(query, k=k, doc=contract)]


# Ces descriptions sont le menu présenté au modèle ; le code ci-dessus reste
# l'autorité qui valide implicitement les noms et exécute les fonctions.
TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "search_contracts",
        "description": "Recherche sémantique dans les conditions générales. Renvoie les clauses les plus pertinentes avec leur source.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Ce que l'on cherche, ex. 'franchise vol' ou 'exclusions dégâts des eaux'"},
            "contract": {"type": "string", "enum": ["habitation", "auto"], "description": "Restreindre à un contrat"},
        }, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "calculate_indemnity",
        "description": "Calcule l'indemnité estimée : vétusté, puis franchise, puis plafond.",
        "parameters": {"type": "object", "properties": {
            "damage_amount": {"type": "number", "description": "Montant des dommages en euros"},
            "deductible": {"type": "number", "description": "Franchise applicable en euros"},
            "ceiling": {"type": "number", "description": "Plafond de garantie en euros"},
            "depreciation_pct": {"type": "number", "description": "Vétusté en %, 0 si rééquipement à neuf"},
        }, "required": ["damage_amount", "deductible"]}}},
    {"type": "function", "function": {
        "name": "check_claim_deadline",
        "description": "Calcule UNE date limite (déclaration de sinistre, dépôt de plainte...) et indique si l'assuré est dans les temps. Un appel par délai.",
        "parameters": {"type": "object", "properties": {
            "event_date": {"type": "string", "description": "Date de découverte du sinistre, format AAAA-MM-JJ"},
            "days_allowed": {"type": "integer", "description": "Délai prévu par le contrat"},
            "business_days": {"type": "boolean", "description": "true pour des jours ouvrés ; false pour des jours calendaires ou des heures (48 h = 2 jours)"},
        }, "required": ["event_date", "days_allowed"]}}},
]
