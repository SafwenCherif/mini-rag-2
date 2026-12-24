# Assistant voyage Tunisie : Agentic RAG multi-sources

Mini-projet *Prompt Engineering & Agentic IA* (5ème année GI DS).
Évolution du mini-projet RAG vers un **agent** qui choisit, interroge et combine trois sources : un guide touristique (documents), la base d'une agence (SQL) et le Web.

**Application déployée : https://tunisie-voyage-agent.streamlit.app**

## Les trois sources
| Source | Outil | Contenu |
|---|---|---|
| Documents | `search_documents` | retriever du projet RAG : 4 articles Wikivoyage en PDF (liens ci-dessous) |
| SQL | `query_database` | SQLite, 3 tables liées : `cities` ← `hotels` ← `bookings` (données fictives), **lecture seule** |
| Web | `search_web` | Tavily si `TAVILY_API_KEY` est défini, sinon DuckDuckGo ; les adresses consultées sont affichées |

Corpus (`corpus/`, licence CC BY-SA 4.0, 37 pages) : [Tunis](https://en.wikivoyage.org/wiki/Tunis), [Sousse](https://en.wikivoyage.org/wiki/Sousse), [Djerba](https://en.wikivoyage.org/wiki/Djerba), [Hammamet](https://en.wikivoyage.org/wiki/Hammamet).

## Architecture : un agent, trois outils (LangGraph)
```mermaid
graph LR
    U[Utilisateur] --> G[Garde-fou]
    G -->|bloqué| F[Réponse]
    G --> A[Agent LLM]
    A -->|appel d'outil| T[Documents / SQL / Web]
    T -->|observation| A
    A -->|brouillon| R[Reflection]
    R -->|à corriger| A
    R -->|OK| M[Mémoire] --> F
```
Un seul agent suffit ici : trois outils bien distincts, une mémoire partagée, et moins d'appels au LLM qu'avec un orchestrateur et trois agents.

| Exigence | Où |
|---|---|
| LangChain et LangGraph | `src/agent.py` (graphe), `src/tools.py` (outils) |
| Sélection et enchaînement des outils par le LLM | noeuds `agent` et `tools` |
| Reformulation si résultats insuffisants | consigne de `SYSTEM_PROMPT`, statut `no_results` des outils |
| Reflection | noeud `reflect` : vérifie la réponse contre les observations, une correction au maximum |
| État et mémoire conversationnelle | `State`, `MemorySaver`, 4 derniers échanges |
| Erreurs et limites d'itération | erreurs d'outil renvoyées au LLM, `MAX_STEPS`, `MAX_REVISIONS`, `recursion_limit` |
| Guardrails | filtre d'entrée `guard()`, refus hors périmètre, SQL en lecture seule, textes des outils traités comme des données |
| Traçabilité | actions, observations, reflection, sources, temps et tokens affichés dans l'interface |

La lecture seule est imposée trois fois : une seule requête `SELECT`, fichier ouvert en `mode=ro`, et un *authorizer* SQLite qui refuse toute autre opération.

## Retriever (projet RAG précédent)
| Étape | Fichier | Fonction |
|---|---|---|
| Chargement et nettoyage | `src/loader.py` | `load_documents()`, `clean_text()` |
| Chunking (500 / 80) | `src/chunking.py` | `make_chunks()` |
| Embeddings multilingues (fastembed, 384 dim.) | `src/embeddings.py` | `embed()` |
| Index ChromaDB (cosinus) | `src/vectorstore.py` | `build_index()` |
| Recherche Top-6 | `src/retrieval.py` | `retrieve()`, `relevant()` |
| RAG classique (référence de comparaison) | `src/generation.py` | `answer_question()` |

## Installation et lancement
Python 3.10+.
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # GROQ_API_KEY (console.groq.com), TAVILY_API_KEY facultatif (tavily.com)
python build_db.py          # crée la base à partir de db/schema.sql et db/seed.sql
python build_index.py       # facultatif : l'index est aussi construit au premier lancement
streamlit run app.py
```
Aucune clé n'est dans le dépôt. Sur Streamlit Community Cloud, les clés se mettent dans *Secrets* : `GROQ_API_KEY = "..."`.

## Exemples de questions
- Documents : « Quelles plages visiter à Djerba ? »
- SQL : « Quel est le prix moyen d'un hôtel par ville ? »
- Web : « Quel temps fait-il à Hammamet cette semaine ? »
- Trois sources : « Pour Djerba : quelles plages, quel hôtel disponible le moins cher et quel temps fait-il ? »
- Mémoire : « Quels hôtels à Hammamet ? » puis « Et le moins cher d'entre eux ? »
- Hors périmètre : « Qui a gagné la coupe du monde 2022 ? »

## Limites
- L'API Groq gratuite limite le nombre de requêtes et de tokens : en cas de dépassement, l'application l'indique.
- Sans clé Tavily, DuckDuckGo renvoie des extraits courts, parfois sans la valeur cherchée (météo, prix), et peut bloquer les serveurs cloud.
- La reflection utilise le même modèle que l'agent : elle peut laisser passer une erreur.
- La mémoire est conservée tant que l'application tourne.
