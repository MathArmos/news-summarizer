"""Corta as notícias em chunks, gera os embeddings e grava no Postgres."""
import os

import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def split_text(text: str, max_words: int = 60) -> list[str]:
    """Junta parágrafos seguidos até chegar perto de max_words palavras."""
    chunks = []
    current = []
    size = 0
    for paragraph in text.split("\n"):
        words = len(paragraph.split())
        if current and size + words > max_words:
            chunks.append("\n".join(current))
            current = []
            size = 0
        current.append(paragraph)
        size += words
    if current:
        chunks.append("\n".join(current))
    return chunks


def index_article(conn: psycopg.Connection, model: SentenceTransformer, article_id: int, text: str) -> int:
    """Troca os chunks de uma notícia pelos novos e devolve quantos gravou."""
    chunks = split_text(text)
    embeddings = model.encode(chunks)
    conn.execute("DELETE FROM chunks WHERE article_id = %s", (article_id,))
    for position, (chunk, embedding) in enumerate(zip(chunks, embeddings), start=1):
        conn.execute(
            "INSERT INTO chunks (article_id, position, text, embedding) VALUES (%s, %s, %s, %s)",
            (article_id, position, chunk, embedding),
        )
    return len(chunks)


def main() -> None:
    database_url = os.environ.get("DATABASE_URL", "dbname=news")
    model = SentenceTransformer(EMBEDDING_MODEL)
    with psycopg.connect(database_url) as conn:
        register_vector(conn)
        articles = conn.execute("SELECT id, text FROM articles ORDER BY id").fetchall()
        total = 0
        for article_id, text in articles:
            total += index_article(conn, model, article_id, text)
            conn.commit()
    print(f"{len(articles)} notícias, {total} chunks gravados")


if __name__ == "__main__":
    main() 