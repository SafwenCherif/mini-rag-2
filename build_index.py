"""Construit l'index vectoriel : python build_index.py"""
from src.chunking import make_chunks
from src.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBED_MODEL
from src.loader import load_clean_pages
from src.vectorstore import build_index

pages = load_clean_pages()
chunks = make_chunks(pages)
print(f"Pages chargées : {len(pages)}")
print(f"Chunks : {len(chunks)} (taille {CHUNK_SIZE}, chevauchement {CHUNK_OVERLAP})")
print(f"Modèle d'embedding : {EMBED_MODEL}")
print(f"Vecteurs indexés : {build_index()}")
