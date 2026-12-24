"""Étapes 7 et 8 : construction du prompt (augmentation) et génération de la réponse."""
import re

from groq import Groq

from src.config import LLM_MODEL, get_api_key
from src.retrieval import relevant, retrieve

NO_ANSWER = "Information insuffisante : le guide ne permet pas de répondre à cette question."

PROMPT_TEMPLATE = """Tu es un guide touristique. Réponds à la QUESTION uniquement à partir du CONTEXTE ci-dessous.
- N'utilise aucune connaissance extérieure au contexte.
- Si le contexte ne contient pas la réponse, réponds exactement : "{no_answer}"
- Plusieurs passages peuvent parler de sujets proches (taxi, bus, location...) : utilise uniquement ceux qui correspondent exactement à la question.
- Recopie les chiffres, prix et noms exactement comme dans le contexte.
- Réponds dans la langue de la question, de façon concise, et cite les passages utilisés sous la forme [n].

CONTEXTE :
{context}

QUESTION : {question}

RÉPONSE :"""


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Étape 7 - Context augmentation : les chunks numérotés (avec ville et page) + la question."""
    context = "\n\n".join(f"[{i}] ({c['city']}, page {c['page']})\n{c['text']}" for i, c in enumerate(chunks, 1))
    return PROMPT_TEMPLATE.format(context=context, question=question, no_answer=NO_ANSWER)


def generate(prompt: str, usage: dict | None = None) -> str:
    """Étape 8 - appel du LLM (Groq). `usage` reçoit le nombre de tokens consommés."""
    client = Groq(api_key=get_api_key())
    resp = client.chat.completions.create(model=LLM_MODEL, temperature=0, reasoning_effort="low",
                                          messages=[{"role": "user", "content": prompt}])
    if usage is not None:
        usage.update(calls=1, tokens_in=resp.usage.prompt_tokens, tokens_out=resp.usage.completion_tokens)
    return (resp.choices[0].message.content or "").strip()


def answer_question(question: str, city: str | None = None) -> dict:
    """Pipeline RAG complet (étapes 6 à 8) : réponse, sources utilisées et chunks récupérés."""
    chunks = retrieve(question, city)
    good = relevant(chunks)
    usage = {"calls": 0, "tokens_in": 0, "tokens_out": 0}
    if not good:                       # rien de assez proche : on n'appelle pas le LLM
        return {"answer": NO_ANSWER, "sources": [], "chunks": chunks, "prompt": None, "usage": usage}
    prompt = build_prompt(question, good)
    text = re.sub(r"【\s*(\d+)[^】]*】", r"[\1]", generate(prompt, usage))
    if NO_ANSWER in text:
        return {"answer": NO_ANSWER, "sources": [], "chunks": chunks, "prompt": prompt, "usage": usage}
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", text) if 0 < int(n) <= len(good)}
    used = [good[i - 1] for i in sorted(cited)] or good
    sources = sorted({(c["city"], c["page"]) for c in used})
    return {"answer": text, "sources": sources, "chunks": chunks, "prompt": prompt, "usage": usage}
