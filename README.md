# Assistant voyage Tunisie : RAG + agent avec base de données

Mini-projet *Prompt Engineering & Agentic IA* (5ème année GI DS).
Un assistant d'agence de voyage qui répond à partir d'un **guide touristique** (RAG sur 4 documents) et d'une **base de données d'hôtels** (lecture et réservation), dans une interface Streamlit.

**Application déployée : https://tunisie-voyage-agent.streamlit.app**

## Ce que fait l'application
- **Questions sur le guide** (visites, plages, transports, restaurants) : réponse avec sources `[Ville p.N]`.
- **Questions sur les hôtels** (prix, étoiles, disponibilités) : l'agent écrit une requête SQL en lecture seule.
- **Questions mixtes** : « Que visiter à Tunis et où dormir pour moins de 120 TND ? » utilise les deux.
- **Réservation** : l'agent prépare la réservation, l'utilisateur la **confirme** avec un bouton, puis elle est écrite dans la base.
- **Hors sujet** : refus explicite (« hors du périmètre »), sans inventer.
- **Mode diagnostic** : outils appelés, requêtes, chunks récupérés avec leur distance. Historique conservé pendant la session.

## Corpus (`corpus/`)
4 articles Wikivoyage en PDF (37 pages) : Tunis, Sousse, Djerba, Hammamet. Voir `corpus/SOURCES.md`.

## Pipeline RAG
| Étape | Fichier | Fonction |
|---|---|---|
| 1 Loading | `src/loader.py` | `load_documents()` |
| 2 Parsing & preprocessing | `src/loader.py` | `clean_text()`, `load_clean_pages()` |
| 3 Chunking & metadata | `src/chunking.py` | `make_chunks()` (500 caractères, chevauchement 80) |
| 4 Embeddings | `src/embeddings.py` | `embed()` (fastembed, `paraphrase-multilingual-MiniLM-L12-v2`, 384 dim.) |
| 5 Indexing & storage | `src/vectorstore.py` | `build_index()` (ChromaDB, HNSW cosinus) |
| 6 Retrieval | `src/retrieval.py` | `retrieve()` (Top-4) |
| 7 Context augmentation | `src/agent.py` | `SYSTEM_PROMPT`, résultat de l'outil `search_guide` |
| 8 Generation | `src/agent.py` | `run_agent()` (Groq `openai/gpt-oss-20b`) |

## Couche agentique
- `src/agent.py` : boucle d'agent écrite à la main. Le LLM choisit parmi 3 outils : `search_guide` (RAG), `query_hotels` (SQL), `prepare_booking`. Budget de 6 appels LLM par question. Filtre d'entrée simple (message vide, trop long, tentative de changer les consignes).
- `src/database.py` : SQLite, tables `hotels` et `bookings` (données fictives).
  - Lecture : un seul `SELECT`, fichier ouvert en lecture seule, SQLite refuse tout sauf la lecture.
  - Écriture en deux temps : `prepare_booking()` vérifie sans rien écrire, `commit_booking()` n'est appelée qu'après le clic sur *Confirmer*.
- `app.py` : interface Streamlit.

## Installation et lancement
Python 3.10+.
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # puis renseigner GROQ_API_KEY (clé gratuite sur console.groq.com)
python build_index.py       # facultatif : l'index est aussi construit au premier lancement
streamlit run app.py
```
Aucune clé n'est dans le dépôt. En déploiement (Streamlit Community Cloud), la clé se met dans *Secrets* : `GROQ_API_KEY = "..."`.

## Exemples de questions
- Guide : « Quelles plages visiter à Djerba ? »
- Base : « Quels hôtels 4 étoiles ou plus à Sousse, et à quel prix ? »
- Mixte : « Que visiter à Tunis et où dormir pour moins de 120 TND ? »
- Action : « Réserve Hotel Medina Palace pour Amine Ben Ali, 2 nuits »
- Hors sujet : « Qui a gagné la coupe du monde 2022 ? »

## Limites
- Le guide est en anglais ; les questions en français fonctionnent grâce à l'embedding multilingue, mais la recherche est un peu moins précise.
- La base ne contient pas la position des hôtels : l'agent ne peut pas dire qu'un hôtel est proche d'un lieu.
- Sur Streamlit Cloud, le fichier SQLite est réinitialisé à chaque redémarrage et partagé entre les visiteurs (bouton *Réinitialiser la base*).
