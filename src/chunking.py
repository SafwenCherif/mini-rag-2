"""Étape 3 : découpage en chunks avec métadonnées."""
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE


def make_chunks(pages: list[dict]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", ". ", " ", ""], keep_separator="end")
    chunks = []
    for p in pages:
        for i, text in enumerate(splitter.split_text(p["text"])):
            chunks.append({
                "id": f"{p['city']}-p{p['page']}-c{i}",
                "text": text,
                "metadata": {"city": p["city"], "source": p["source"], "page": p["page"], "chunk": i},
            })
    return chunks
