import sqlite3
import uuid

import pandas as pd
import streamlit as st

from src.agent import run_agent
from src.config import DB_PATH
from src.database import build_db
from src.vectorstore import ensure_index

st.set_page_config(page_title="Assistant voyage Tunisie", page_icon="🌴", layout="wide")

EXAMPLES = [
    "Quelles plages visiter à Djerba ?",
    "Quel est le prix moyen d'un hôtel par ville ?",
    "Quel temps fait-il à Hammamet cette semaine ?",
    "Que visiter à Sousse et quel hôtel 3 étoiles y réserver ?",
    "Qui a gagné la coupe du monde 2022 ?",
]
TOOL_LABELS = {"search_documents": "Documents", "query_database": "Base SQL", "search_web": "Web"}


@st.cache_resource(show_spinner="Préparation de l'index du guide...")
def prepare():
    ensure_index()
    if not DB_PATH.exists():
        build_db()


def read_table(name: str) -> pd.DataFrame:
    conn = sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        return pd.read_sql_query(f"SELECT * FROM {name}", conn)
    finally:
        conn.close()


prepare()
st.session_state.setdefault("messages", [])   # affichage
st.session_state.setdefault("thread_id", str(uuid.uuid4()))   # mémoire de l'agent

# ---------------------------------------------------------------- barre latérale
with st.sidebar:
    st.header("Paramètres")
    trace = st.checkbox("Afficher la trace de l'agent", value=True)
    if st.button("Nouvelle conversation"):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

st.title("🌴 Assistant voyage Tunisie")
st.caption("Agentic RAG : guide touristique (documents), base de l'agence (SQL, lecture seule) et recherche Web.")

with st.expander("Voir la base de données (cities, hotels, bookings)"):
    for name in ("cities", "hotels", "bookings"):
        st.caption(name)
        st.dataframe(read_table(name), hide_index=True)


def show_trace(steps: list[dict]):
    for n, step in enumerate(steps, 1):
        if step["type"] != "tool":
            label = "Reflection" if step["type"] == "reflection" else "Garde-fou"
            st.markdown(f"**{n}. {label}** : {step['detail']}")
            continue
        res = step["result"]
        st.markdown(f"**{n}. Action : {TOOL_LABELS.get(step['tool'], step['tool'])}** — statut : `{res['status']}`")
        st.code(step["args"].get("sql") or step["args"].get("query", ""),
                language="sql" if "sql" in step["args"] else None, wrap_lines=True)
        st.caption("Observation")
        if res.get("passages"):
            for p in res["passages"]:
                st.markdown(f"{p['source']} — distance {p['distance']}")
                st.text(p["text"])
        elif res.get("results"):
            for r in res["results"]:
                st.markdown(f"[{r['title']}]({r['url']})")
                st.text(r["snippet"])
        elif res.get("rows"):
            st.dataframe(pd.DataFrame(res["rows"], columns=res["columns"]), hide_index=True)
        elif res.get("error"):
            st.warning(res["error"])


def show_message(m: dict):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] != "assistant":
            return
        if m["sources"]:
            st.markdown("**Sources consultées :** " + " · ".join(m["sources"]))
        x = m["metrics"]
        st.caption(f"{x['seconds']} s · {x['calls']} appels LLM · {x['tokens_in']} + {x['tokens_out']} tokens")
        if trace and m["steps"]:
            with st.expander("Trace de l'agent"):
                show_trace(m["steps"])


for m in st.session_state.messages:
    show_message(m)

# ---------------------------------------------------------------- saisie
if not st.session_state.messages:
    st.write("Exemples :")
    cols = st.columns(len(EXAMPLES))
    for col, ex in zip(cols, EXAMPLES):
        if col.button(ex):
            st.session_state.example = ex
            st.rerun()

question = st.chat_input("Posez votre question...") or st.session_state.pop("example", None)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.spinner("L'agent réfléchit..."):
        result = run_agent(question, st.session_state.thread_id)
    st.session_state.messages.append({"role": "assistant", "content": result["answer"], "steps": result["steps"],
                                      "sources": result["sources"], "metrics": result["metrics"]})
    st.rerun()
