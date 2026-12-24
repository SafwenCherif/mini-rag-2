import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = BASE_DIR / "corpus"
CHROMA_DIR = BASE_DIR / "chroma_db"
DB_PATH = BASE_DIR / "db" / "tourisme.db"
COLLECTION = "guide_tunisie"

# Chaque ville a son document dans corpus/
DOCUMENTS = {
    "Tunis": "Tunis.pdf",
    "Sousse": "Sousse.pdf",
    "Djerba": "Djerba.pdf",
    "Hammamet": "Hammamet.pdf",
}

# Chunking (en caractères)
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80

# Embeddings multilingues (le guide est en anglais, les questions peuvent être en français)
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Retrieval
TOP_K = 6
MAX_DISTANCE = 0.65   # au-delà (distance cosinus), un passage est jugé hors sujet

# LLM (Groq), identique pour le RAG classique et l'agent
LLM_MODEL = os.environ.get("LLM_MODEL", "openai/gpt-oss-120b")

# Limites de l'agent
MAX_STEPS = 5         # appels "décision" du LLM par question
MAX_REVISIONS = 1     # corrections demandées par la reflection
MEMORY_TURNS = 4      # échanges précédents gardés en mémoire


def get_secret(name: str) -> str | None:
    """Clé API : variable d'environnement, fichier .env ou secrets Streamlit."""
    value = os.environ.get(name)
    if value:
        return value
    env = BASE_DIR / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith(f"{name}="):
                return line.split("=", 1)[1].strip().strip('"\'') or None
    try:
        import streamlit as st
        return st.secrets.get(name)
    except Exception:
        return None


def get_api_key() -> str | None:
    return get_secret("GROQ_API_KEY")
