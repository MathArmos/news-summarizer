"""Grava e lê notícias e resumos no PostgreSQL."""
from datetime import datetime

import psycopg


def save_article(
    conn: psycopg.Connection,
    title: str,
    source: str | None,
    url: str,
    text: str,
    published_at: datetime | None = None,
) -> int:
    """Grava uma notícia e devolve o id dela. Se a url já existe, atualiza a notícia."""
    row = conn.execute(
        """
        INSERT INTO articles (title, source, url, text, published_at)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (url) DO UPDATE
        SET title = EXCLUDED.title, source = EXCLUDED.source, text = EXCLUDED.text,
            published_at = COALESCE(EXCLUDED.published_at, articles.published_at)
        RETURNING id
        """,
        (title, source, url, text, published_at),
    ).fetchone()
    if row is None:
        raise RuntimeError("O Postgres não devolveu o id da notícia.")
    return row[0]


def save_summary(conn: psycopg.Connection, article_id: int, summary: str, model: str) -> None:
    """Grava um resumo ligado à notícia article_id."""
    conn.execute(
        "INSERT INTO summaries (article_id, summary, model) VALUES (%s, %s, %s)",
        (article_id, summary, model),
    )


def load_summaries(conn: psycopg.Connection) -> list[tuple[str, str]]:
    """Lê os resumos do banco e devolve uma lista de pares (título, resumo)."""
    return conn.execute(
        """
        SELECT articles.title, summaries.summary
        FROM summaries
        JOIN articles ON articles.id = summaries.article_id
        ORDER BY summaries.id
        """
    ).fetchall()
