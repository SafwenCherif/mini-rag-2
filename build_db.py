"""Crée et alimente la base SQL : python build_db.py"""
from src.database import build_db, run_select

build_db()
for table in ("cities", "hotels", "bookings"):
    print(f"{table} : {run_select(f'SELECT COUNT(*) FROM {table}')['rows'][0][0]} lignes")
