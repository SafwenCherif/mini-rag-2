"""Étape 4 : embeddings (fastembed, modèle multilingue exécuté en local)."""
from fastembed import TextEmbedding

from src.config import EMBED_MODEL

_model = None


def _get_model() -> TextEmbedding:
    global _model
    if _model is None:
        _model = TextEmbedding(EMBED_MODEL)
    return _model


def embed(texts: list[str]) -> list[list[float]]:
    return [v.tolist() for v in _get_model().embed(texts)]
