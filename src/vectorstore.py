"""Étape 5 : indexation et stockage des vecteurs dans ChromaDB."""
import chromadb

from src.chunking import make_chunks
from src.config import CHROMA_DIR, COLLECTION
from src.embeddings import embed
from src.loader import load_clean_pages


def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def build_index() -> int:
    """Construit l'index complet et renvoie le nombre de vecteurs stockés."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    chunks = make_chunks(load_clean_pages())
    col.add(ids=[c["id"] for c in chunks], documents=[c["text"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks], embeddings=embed([c["text"] for c in chunks]))
    return col.count()


def ensure_index() -> None:
    """Construit l'index au premier lancement (utile pour le déploiement)."""
    try:
        if get_collection().count() > 0:
            return
    except Exception:
        pass
    build_index()
