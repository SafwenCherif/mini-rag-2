import re
import sqlite3

import pandas as pd
import streamlit as st

from src.agent import run_agent
from src.config import DB_PATH
from src.database import commit_booking, init_db, reset_db
from src.vectorstore import ensure_index

st.set_page_config(page_title="Assistant voyage Tunisie", page_icon="🌴", layout="wide")

EXAMPLES = [
    "Quelles plages visiter à Djerba ?",
    "Quels hôtels 4 étoiles ou plus à Sousse, et à quel prix ?",
    "Que visiter à Tunis et où dormir pour moins de 120 TND ?",
    "Réserve Hotel Medina Palace pour Amine Ben Ali, 2 nuits",
    "Qui a gagné la coupe du monde 2022 ?",
]


@st.cache_resource(show_spinner="Préparation de l'index du guide...")
def prepare():
    ensure_index()
    init_db()


def read_table(name: str) -> pd.DataFrame:
    conn = sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        return pd.read_sql_query(f"SELECT * FROM {name}", conn)
    finally:
        conn.close()


prepare()
st.session_state.setdefault("messages", [])   # {"role", "content", "steps"}
st.session_state.setdefault("pending", None)

# ---------------------------------------------------------------- barre latérale
with st.sidebar:
    st.header("Paramètres")
    diagnostic = st.checkbox("Mode diagnostic (outils et chunks récupérés)", value=True)
    if st.button("Réinitialiser la base"):
        reset_db()
        st.session_state.pending = None
        st.rerun()
    if st.button("Effacer la conversation"):
        st.session_state.messages = []
        st.session_state.pending = None
        st.rerun()

st.title("🌴 Assistant voyage Tunisie")
st.caption("Guide touristique (RAG sur 4 documents) + base d'hôtels (lecture et réservation).")

with st.expander("Voir la base de données (hotels et bookings)"):
    left, right = st.columns([3, 2])
    left.caption("hotels")
    left.dataframe(read_table("hotels"), hide_index=True, use_container_width=True)
    right.caption("bookings")
    right.dataframe(read_table("bookings"), hide_index=True, use_container_width=True)


def show_steps(steps: list[dict]):
    for s in steps:
        res = s["result"]
        st.markdown(f"**Outil `{s['tool']}`** — arguments : `{s['args']}` — statut : `{res['status']}`")
        if s["tool"] == "search_guide":
            for i, c in enumerate(res.get("retrieved", []), 1):
                st.markdown(f"[{i}] {c['city']} p.{c['page']} — distance {c['distance']}")
                st.text(c["text"])
        elif res.get("rows"):
            st.dataframe(pd.DataFrame(res["rows"], columns=res["columns"]), hide_index=True)
        elif res.get("error"):
            st.warning(res["error"])


def show_message(m: dict):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("steps") and diagnostic:
            with st.expander("Détail de l'agent"):
                show_steps(m["steps"])


for m in st.session_state.messages:
    show_message(m)

# ---------------------------------------------------------------- confirmation d'une réservation
pending = st.session_state.pending
if pending:
    with st.chat_message("assistant"):
        st.info(f"**Réservation à confirmer**\n\n{pending['hotel']} ({pending['city']}) — client : {pending['guest']} — "
                f"{pending['rooms']} chambre(s) × {pending['nights']} nuit(s) × {pending['price_per_night']} TND = **{pending['total']} TND**.\n\n"
                "Cette action modifie la base de données.")
        ok, no = st.columns(2)
        if ok.button("Confirmer", type="primary"):
            done = commit_booking(pending)
            text = ("Réservation enregistrée : " + f"{pending['hotel']}, {pending['guest']}, {pending['rooms']} chambre(s), {pending['nights']} nuit(s)."
                    if done else "La réservation n'a pas pu être enregistrée (plus de chambre disponible).")
            st.session_state.messages.append({"role": "assistant", "content": text})
            st.session_state.pending = None
            st.rerun()
        if no.button("Annuler"):
            st.session_state.messages.append({"role": "assistant", "content": "Réservation annulée. Rien n'a été modifié."})
            st.session_state.pending = None
            st.rerun()

# ---------------------------------------------------------------- saisie
if not st.session_state.messages:
    st.write("Exemples :")
    cols = st.columns(len(EXAMPLES))
    for col, ex in zip(cols, EXAMPLES):
        if col.button(ex, use_container_width=True):
            st.session_state.example = ex
            st.rerun()

question = st.chat_input("Posez votre question...") or st.session_state.pop("example", None)
if question and not st.session_state.pending:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[-6:]]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.spinner("L'agent réfléchit..."):
        result = run_agent(question, history)
    if result["pending"]:
        st.session_state.pending = result["pending"]
        result["answer"] = "J'ai préparé la réservation ci-dessous, merci de la confirmer."
    st.session_state.messages.append({"role": "assistant", "content": result["answer"], "steps": result["steps"]})
    st.rerun()
elif question:
    st.warning("Confirmez ou annulez d'abord la réservation en cours.")
