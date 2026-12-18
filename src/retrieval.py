"""Étape 6 : recherche des Top-k chunks les plus proches de la question."""
from src.config import MAX_DISTANCE, TOP_K
from src.embeddings import embed
from src.vectorstore import get_collection


def retrieve(question: str, city: str | None = None, k: int = TOP_K) -> list[dict]:
    where = {"city": city} if city else None
    res = get_collection().query(query_embeddings=embed([question]), n_results=k, where=where)
    chunks = []
    for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        chunks.append({"text": text, "city": meta["city"], "page": meta["page"],
                       "source": meta["source"], "distance": round(dist, 3)})
    return chunks


def relevant(chunks: list[dict]) -> list[dict]:
    return [c for c in chunks if c["distance"] <= MAX_DISTANCE]
