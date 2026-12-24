"""Les trois outils de l'agent : documents (RAG), base SQL et Web."""
from langchain_core.tools import tool

from src.database import SCHEMA, run_select
from src.retrieval import relevant, retrieve
from src.websearch import web_search


@tool
def search_documents(query: str) -> dict:
    """Cherche dans le guide touristique (Tunis, Sousse, Djerba, Hammamet) : visites, plages,
    transports, restaurants, histoire, conseils. Le guide est en anglais : écris la requête
    en anglais, sous forme de phrase complète."""
    passages = relevant(retrieve(query))
    if not passages:
        return {"status": "no_results"}
    return {"status": "ok", "passages": [
        {"source": f"[{c['city']} p.{c['page']}]", "text": c["text"], "distance": c["distance"]}
        for c in passages]}


@tool
def query_database(sql: str) -> dict:
    """Interroge la base SQL de l'agence (hôtels, prix, étoiles, chambres, réservations) avec une
    seule requête SELECT. Jointures, filtres et agrégations sont possibles."""
    return run_select(sql)


query_database.description += "\nSchéma :\n" + SCHEMA


@tool
def search_web(query: str) -> dict:
    """Cherche sur le Web les informations externes ou récentes absentes du guide et de la base :
    météo, actualités, événements, horaires ou tarifs actuels, taux de change."""
    results = web_search(query)
    return {"status": "ok", "results": results} if results else {"status": "no_results"}


TOOLS = [search_documents, query_database, search_web]


def sources_of(name: str, result: dict) -> list[str]:
    """Sources consultées par un appel d'outil réussi."""
    if result.get("status") != "ok":
        return []
    if name == "search_documents":
        return [p["source"] for p in result["passages"]]
    if name == "search_web":
        return [r["url"] for r in result["results"]]
    return ["Base SQL (cities, hotels, bookings)"]
