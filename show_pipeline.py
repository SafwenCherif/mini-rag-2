"""Affiche les résultats intermédiaires du pipeline : python show_pipeline.py"""
import pymupdf

from src.chunking import make_chunks
from src.config import CHUNK_OVERLAP, CHUNK_SIZE, CORPUS_DIR, DOCUMENTS, EMBED_MODEL
from src.embeddings import embed
from src.loader import clean_text, load_clean_pages, load_documents
from src.vectorstore import get_collection

print("=== 1. Documents chargés ===")
print(f"{'fichier':<16}{'ville':<10}{'pages':>6}{'taille (Ko)':>13}")
for city, filename in DOCUMENTS.items():
    path = CORPUS_DIR / filename
    with pymupdf.open(path) as doc:
        print(f"{filename:<16}{city:<10}{len(doc):>6}{path.stat().st_size // 1024:>13}")

print("\n=== 2. Texte extrait (Djerba, page 1) : brut puis nettoyé ===")
raw = next(p["text"] for p in load_documents() if p["city"] == "Djerba" and p["page"] == 1)
start = raw.index("Public buses")
cleaned = clean_text(raw)
print("BRUT   :", repr(raw[start:start + 600]))
print("NETTOYÉ:", repr(cleaned[cleaned.index("Public buses"):][:520]))

pages = load_clean_pages()
chunks = make_chunks(pages)
print(f"\n=== 3. Chunking : {len(chunks)} chunks (taille {CHUNK_SIZE}, chevauchement {CHUNK_OVERLAP} caractères) ===")
for c in (chunks[30], chunks[120]):
    print("\nid       :", c["id"])
    print("metadata :", c["metadata"])
    print("texte    :", c["text"])

print("\n=== 4-5. Embeddings et index ===")
print("Modèle d'embedding :", EMBED_MODEL)
print("Dimension des vecteurs :", len(embed(["test"])[0]))
col = get_collection()
print(f"Vecteurs indexés dans Chroma (collection '{col.name}', distance cosinus) : {col.count()}")
