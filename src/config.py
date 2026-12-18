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

# LLM (Groq)
LLM_MODEL = "openai/gpt-oss-120b"
MAX_STEPS = 6         # appels LLM maximum par question


def get_api_key() -> str | None:
    """Clé Groq : variable d'environnement, fichier .env ou secrets Streamlit."""
    key = os.environ.get("GROQ_API_KEY")
    if key:
        return key
    env = BASE_DIR / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("GROQ_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"\'')
    try:
        import streamlit as st
        return st.secrets.get("GROQ_API_KEY")
    except Exception:
        return None
