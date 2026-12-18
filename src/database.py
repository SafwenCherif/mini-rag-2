"""Base de données SQLite : hôtels et réservations (données fictives)."""
import re
import sqlite3
from datetime import date

from src.config import DB_PATH

SCHEMA = """
CREATE TABLE hotels (
    hotel_id        INTEGER PRIMARY KEY,
    name            TEXT NOT NULL UNIQUE,
    city            TEXT NOT NULL,      -- Tunis, Sousse, Djerba ou Hammamet
    stars           INTEGER NOT NULL,   -- 1 à 5
    price_per_night INTEGER NOT NULL,   -- en dinars tunisiens (TND)
    rooms_available INTEGER NOT NULL
);
CREATE TABLE bookings (
    booking_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    hotel_id    INTEGER NOT NULL REFERENCES hotels(hotel_id),
    guest_name  TEXT NOT NULL,
    nights      INTEGER NOT NULL,
    rooms       INTEGER NOT NULL,
    total_price INTEGER NOT NULL,
    booked_on   TEXT NOT NULL
);
"""

HOTELS = [
    (1, "Hotel Medina Palace", "Tunis", 4, 180, 5),
    (2, "Hotel Carthage Center", "Tunis", 3, 110, 8),
    (3, "Auberge Bab Souika", "Tunis", 2, 60, 10),
    (4, "Sousse Beach Resort", "Sousse", 5, 260, 4),
    (5, "Hotel Kasbah Sousse", "Sousse", 3, 120, 6),
    (6, "Residence El Kantaoui", "Sousse", 4, 190, 0),
    (7, "Djerba Sun Resort", "Djerba", 5, 280, 3),
    (8, "Hotel Houmt Souk", "Djerba", 3, 100, 7),
    (9, "Maison d'hotes Erriadh", "Djerba", 2, 70, 4),
    (10, "Hammamet Palm Club", "Hammamet", 4, 210, 6),
    (11, "Hotel Yasmine Beach", "Hammamet", 5, 300, 2),
    (12, "Pension Medina Hammamet", "Hammamet", 2, 55, 9),
]

BOOKINGS = [
    (1, 1, "Sami Trabelsi", 2, 1, 360, "2026-12-01"),
    (2, 4, "Ines Gharbi", 5, 1, 1300, "2026-12-03"),
    (3, 7, "Karim Mansour", 3, 1, 840, "2026-12-05"),
]


def init_db() -> None:
    """Crée et remplit la base au premier lancement."""
    if DB_PATH.exists():
        conn = sqlite3.connect(DB_PATH)
        columns = [r[1] for r in conn.execute("PRAGMA table_info(bookings)")]
        conn.close()
        if "rooms" in columns:
            return
        DB_PATH.unlink()          # ancien schéma : on recrée la base
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO hotels VALUES (?,?,?,?,?,?)", HOTELS)
    conn.executemany("INSERT INTO bookings VALUES (?,?,?,?,?,?,?)", BOOKINGS)
    conn.commit()
    conn.close()


def reset_db() -> None:
    DB_PATH.unlink(missing_ok=True)
    init_db()


# --- Lecture : SELECT uniquement -------------------------------------------------

_READ_ONLY = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
MAX_ROWS = 30


def _authorizer(action, *_):
    return sqlite3.SQLITE_OK if action in _READ_ONLY else sqlite3.SQLITE_DENY


def run_select(sql: str) -> dict:
    """Exécute une requête de lecture. Les erreurs sont renvoyées, jamais levées."""
    sql = (sql or "").strip().rstrip(";")
    if not re.match(r"select\b", sql, re.I):
        return {"status": "error", "error": "Seules les requêtes SELECT sont autorisées."}
    if ";" in sql:
        return {"status": "error", "error": "Une seule requête à la fois."}
    init_db()
    conn = sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)   # fichier ouvert en lecture seule
    conn.set_authorizer(_authorizer)                                   # et SQLite refuse tout sauf SELECT
    try:
        cur = conn.execute(sql)
        columns = [c[0] for c in cur.description]
        rows = [list(r) for r in cur.fetchmany(MAX_ROWS)]
    except sqlite3.Error as exc:
        return {"status": "error", "error": f"Erreur SQL : {exc}"}
    finally:
        conn.close()
    if not rows:
        return {"status": "no_results", "message": "Aucune ligne."}
    return {"status": "ok", "columns": columns, "rows": rows}


# --- Écriture : en deux temps (préparer, puis confirmer par l'humain) ------------

def prepare_booking(hotel_name: str, guest_name: str, nights, rooms=1) -> dict:
    """Vérifie la demande sans rien écrire."""
    try:
        nights, rooms = int(nights), int(rooms)
    except (TypeError, ValueError):
        return {"status": "error", "error": "Le nombre de nuits et de chambres doit être un entier."}
    if not 1 <= rooms <= 5:
        return {"status": "error", "error": "Le nombre de chambres doit être entre 1 et 5."}
    if not 1 <= nights <= 30:
        return {"status": "error", "error": "Le nombre de nuits doit être entre 1 et 30."}
    guest_name = (guest_name or "").strip()
    if not re.fullmatch(r"[A-Za-zÀ-ÿ'. -]{3,60}", guest_name) or "missing" in guest_name.lower():
        return {"status": "error", "error": "Le nom du client est manquant : demande-le à l'utilisateur."}

    init_db()
    conn = sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT hotel_id, name, city, price_per_night, rooms_available FROM hotels "
                            "WHERE lower(name) LIKE ?", (f"%{(hotel_name or '').strip().lower()}%",)).fetchall()
    finally:
        conn.close()
    if len(rows) != 1:
        return {"status": "error", "error": "Hôtel introuvable ou ambigu.",
                "hint": "Utilisez query_hotels pour trouver le nom exact."}
    hotel_id, name, city, price, available = rows[0]
    if available < rooms:
        return {"status": "error", "error": f"{name} n'a que {available} chambre(s) disponible(s)."}
    return {"status": "ok", "hotel_id": hotel_id, "hotel": name, "city": city, "guest": guest_name,
            "nights": nights, "rooms": rooms, "price_per_night": price, "total": price * nights * rooms}


def commit_booking(prepared: dict) -> bool:
    """Écrit la réservation. Appelée uniquement après la confirmation de l'utilisateur."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    try:
        updated = conn.execute("UPDATE hotels SET rooms_available = rooms_available - ? "
                               "WHERE hotel_id = ? AND rooms_available >= ?",
                               (prepared["rooms"], prepared["hotel_id"], prepared["rooms"])).rowcount
        if updated != 1:
            return False
        conn.execute("INSERT INTO bookings (hotel_id, guest_name, nights, rooms, total_price, booked_on) "
                     "VALUES (?,?,?,?,?,?)", (prepared["hotel_id"], prepared["guest"], prepared["nights"],
                                              prepared["rooms"], prepared["total"], date.today().isoformat()))
        conn.commit()
        return True
    finally:
        conn.close()
