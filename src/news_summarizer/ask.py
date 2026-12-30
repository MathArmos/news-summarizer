"""Responde a uma pergunta com o Claude, usando as notícias do banco e citando as fontes."""
import os
import sys

import anthropic
import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from news_summarizer.index import EMBEDDING_MODEL
from news_summarizer.search import search_hybrid
from news_summarizer.summarizer import summarize


def load_sources(conn: psycopg.Connection, ids: list[int]) -> list[dict[str, str]]:
    """Busca o texto de cada chunk com o título, a data e o link da notícia."""
    sources = []
    for chunk_id in ids:
        row = conn.execute(
            """
            SELECT articles.title, to_char(articles.published_at, 'DD/MM/YYYY'), articles.url, chunks.text
            FROM chunks
            JOIN articles ON articles.id = chunks.article_id
            WHERE chunks.id = %s
            """,
            (chunk_id,),
        ).fetchone()
        if row:
            sources.append({"title": row[0], "date": row[1] or "sem data", "url": row[2], "text": row[3]})
    return sources


def build_question_prompt(question: str, sources: list[dict[str, str]]) -> str:
    """Monta o pedido com os trechos numerados e a pergunta."""
    excerpts = ""
    for number, source in enumerate(sources, start=1):
        excerpts += f"[{number}] {source['title']} ({source['date']})\n{source['text']}\n\n"

    return f"""Responda à pergunta usando só os trechos de notícias abaixo.
Depois de cada informação, cite o número do trecho, assim: [1]. Para dois trechos, use [1][2].
Se a resposta não estiver nos trechos, responda só: Não encontrei nas notícias.

<trechos>
{excerpts}</trechos>

Pergunta: {question}"""


def main() -> None:
    question = sys.argv[1]
    database_url = os.environ.get("DATABASE_URL", "dbname=news")
    model = SentenceTransformer(EMBEDDING_MODEL)
    with psycopg.connect(database_url) as conn:
        register_vector(conn)
        sources = load_sources(conn, search_hybrid(conn, model, question))

    answer = summarize(anthropic.Anthropic(), build_question_prompt(question, sources))
    print(f"\n{answer}\n\nFontes:")
    for number, source in enumerate(sources, start=1):
        if f"[{number}]" in answer:
            print(f"[{number}] {source['title']} ({source['date']})\n    {source['url']}")


if __name__ == "__main__":
    main()