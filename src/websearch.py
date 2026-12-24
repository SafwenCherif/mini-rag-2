"""Recherche Web : Tavily si TAVILY_API_KEY est défini, sinon DuckDuckGo (sans clé)."""
import re

import requests
from ddgs import DDGS
from ddgs.exceptions import DDGSException

from src.config import get_secret


_VALUE = re.compile(r"\d+[.,]\d{2,}|\d+\s?°")   # taux, prix, température


def _page_excerpt(url: str, size: int = 700) -> str:
    """Passage d'une page autour de la première valeur chiffrée (les extraits du moteur en ont rarement)."""
    try:
        text = " ".join(DDGS(timeout=10).extract(url, fmt="text_plain")["content"].split())
    except Exception:
        return ""
    match = _VALUE.search(text)
    start = max(match.start() - 200, 0) if match else 0
    return text[start:start + size]


def web_search(query: str, max_results: int = 4) -> list[dict]:
    key = get_secret("TAVILY_API_KEY")
    if key:
        resp = requests.post("https://api.tavily.com/search", timeout=20,
                             headers={"Authorization": f"Bearer {key}"},
                             json={"query": query, "max_results": max_results})
        resp.raise_for_status()
        found = [(r["title"], r["url"], r["content"]) for r in resp.json()["results"]]
    else:
        try:
            raw = DDGS(timeout=20).text(query, max_results=max_results * 2)
        except DDGSException as exc:
            if "No results" in str(exc):      # recherche infructueuse : l'agent reformulera
                return []
            raise
        hits = [r for r in raw if r["href"].startswith("http")][:max_results]   # liens de redirection écartés
        found = [(r["title"], r["href"], r["body"] + (" … " + _page_excerpt(r["href"]) if i < 2 else ""))
                 for i, r in enumerate(hits)]
    return [{"title": t, "url": u, "snippet": s[:1000]} for t, u, s in found]
