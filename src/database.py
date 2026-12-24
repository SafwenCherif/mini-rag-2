"""Base SQLite (cities, hotels, bookings) : création et accès en lecture seule."""
import sqlite3

from src.config import BASE_DIR, DB_PATH

SCHEMA_FILE = BASE_DIR / "db" / "schema.sql"
SEED_FILE = BASE_DIR / "db" / "seed.sql"
SCHEMA = SCHEMA_FILE.read_text(encoding="utf-8")


def build_db() -> None:
    """(Re)crée la base à partir de db/schema.sql et db/seed.sql."""
    DB_PATH.unlink(missing_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    conn.executescript(SEED_FILE.read_text(encoding="utf-8"))
    conn.commit()
    conn.close()


# --- Lecture seule : un seul SELECT, fichier ouvert en mode=ro, authorizer SQLite ---

_READ_ONLY = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
              sqlite3.SQLITE_RECURSIVE}


def _authorize(action, *_):
    return sqlite3.SQLITE_OK if action in _READ_ONLY else sqlite3.SQLITE_DENY


def run_select(sql: str, max_rows: int = 30) -> dict:
    query = sql.strip().rstrip(";").strip()
    if not query.lower().startswith(("select", "with")) or ";" in query:
        return {"status": "refused", "error": "Lecture seule : une unique requête SELECT est autorisée."}
    conn = sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)
    conn.set_authorizer(_authorize)
    try:
        cur = conn.execute(query)
        columns = [d[0] for d in cur.description]
        rows = [list(r) for r in cur.fetchmany(max_rows)]
    except sqlite3.Error as exc:
        return {"status": "error", "error": f"Erreur SQL : {exc}"}
    finally:
        conn.close()
    return {"status": "ok" if rows else "no_results", "columns": columns, "rows": rows}
