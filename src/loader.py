"""Étapes 1 et 2 : chargement des PDF, extraction et nettoyage du texte."""
import re

import pymupdf

from src.config import CORPUS_DIR, DOCUMENTS


def load_documents() -> list[dict]:
    """Étape 1 - Loading : un dict par page de chaque PDF du corpus."""
    pages = []
    for city, filename in DOCUMENTS.items():
        with pymupdf.open(CORPUS_DIR / filename) as doc:
            for number, page in enumerate(doc, start=1):
                pages.append({"city": city, "source": filename, "page": number,
                              "text": page.get_text("text")})
    return pages


def clean_text(text: str) -> str:
    """Étape 2 - Preprocessing : nettoyage du texte extrait."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # mots coupés en fin de ligne
    text = re.sub(r"\(\s*https?://[^)]*\)", "", text)   # URL entre parenthèses (même coupée sur 2 lignes)
    text = re.sub(r"https?://\S+", "", text)           # autres URL : inutiles pour la recherche
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)       # retour simple -> espace
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_clean_pages() -> list[dict]:
    pages = load_documents()
    for p in pages:
        p["text"] = clean_text(p["text"])
    return [p for p in pages if p["text"]]
