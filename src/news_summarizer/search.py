"""Busca chunks por significado, por palavra e das duas formas juntas (RRF)."""
import os
import re
import sys

import psycopg
from pgvector.psycopg import register_vector
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from news_summarizer.index import EMBEDDING_MODEL

STOPWORDS = set("a o as os um uma de do da dos das em no na nos nas e é que qual quais quem foi para por com se".split())


def search_by_meaning(conn: psycopg.Connection, model: SentenceTransformer, question: str, k: int = 10) -> list[int]:
    """Devolve os ids dos k chunks com o vetor mais próximo do vetor da pergunta."""
    embedding = model.encode(question)
    rows = conn.execute(
        "SELECT id FROM chunks ORDER BY embedding <=> %s LIMIT %s",
        (embedding, k),
    ).fetchall()
    return [row[0] for row in rows]


def split_words(text: str) -> list[str]:
    """Separa o texto em palavras minúsculas, sem as muito comuns."""
    return [word for word in re.findall(r"\w+", text.lower()) if word not in STOPWORDS]


def search_by_word(conn: psycopg.Connection, question: str, k: int = 10) -> list[int]:
    """Devolve os ids dos k chunks com maior nota no BM25."""
    rows = conn.execute("SELECT id, text FROM chunks ORDER BY id").fetchall()
    bm25 = BM25Okapi([split_words(text) for chunk_id, text in rows])
    scores = bm25.get_scores(split_words(question))
    order = sorted(range(len(rows)), key=lambda i: scores[i], reverse=True)
    return [rows[i][0] for i in order[:k] if scores[i] > 0]


def rrf(rankings: list[list[int]], k: int = 5) -> list[int]:
    """Junta várias listas de ids numa só: cada posição vale 1 / (60 + posição)."""
    points: dict[int, float] = {}
    for ranking in rankings:
        for position, chunk_id in enumerate(ranking, start=1):
            points[chunk_id] = points.get(chunk_id, 0) + 1 / (60 + position)
    return sorted(points, key=lambda chunk_id: points[chunk_id], reverse=True)[:k]


def search_hybrid(conn: psycopg.Connection, model: SentenceTransformer, question: str, k: int = 5) -> list[int]:
    """Faz as duas buscas e junta os resultados com RRF."""
    return rrf([search_by_meaning(conn, model, question), search_by_word(conn, question)], k)


def show(conn: psycopg.Connection, name: str, ids: list[int]) -> None:
    """Mostra na tela o título da notícia e o começo de cada chunk."""
    print(f"\n{name}")
    for position, chunk_id in enumerate(ids, start=1):
        row = conn.execute(
            """
            SELECT articles.title, chunks.text
            FROM chunks
            JOIN articles ON articles.id = chunks.article_id
            WHERE chunks.id = %s
            """,
            (chunk_id,),
        ).fetchone()
        if row:
            print(f"{position}. [{row[0][:45]}] {row[1][:70]}")


def main() -> None:
    question = sys.argv[1]
    database_url = os.environ.get("DATABASE_URL", "dbname=news")
    model = SentenceTransformer(EMBEDDING_MODEL)
    with psycopg.connect(database_url) as conn:
        register_vector(conn)
        show(conn, "Por significado", search_by_meaning(conn, model, question, k=3))
        show(conn, "Por palavra", search_by_word(conn, question, k=3))
        show(conn, "Híbrida (RRF)", search_hybrid(conn, model, question, k=3))


if __name__ == "__main__":
    main()