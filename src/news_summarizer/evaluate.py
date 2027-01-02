"""Mede quantos dos chunks certos cada busca encontra (Recall@5 e Recall@20)."""
import json
import os
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from news_summarizer.index import EMBEDDING_MODEL
from news_summarizer.search import search_by_meaning, search_by_word, search_hybrid


def recall_at_k(found: list[int], relevant: list[int], k: int) -> float:
    """Devolve a fração dos chunks relevantes que aparece nos k primeiros encontrados."""
    hits = [chunk_id for chunk_id in relevant if chunk_id in found[:k]]
    return len(hits) / len(relevant)


def load_relevant_ids(conn: psycopg.Connection, pairs: list[list[int]]) -> list[int]:
    """Troca cada par [notícia, posição] do gabarito pelo id do chunk no banco."""
    ids = []
    for article_id, position in pairs:
        row = conn.execute(
            "SELECT id FROM chunks WHERE article_id = %s AND position = %s",
            (article_id, position),
        ).fetchone()
        if row is None:
            raise ValueError(f"O chunk [{article_id}, {position}] não existe no banco.")
        ids.append(row[0])
    return ids


def main() -> None:
    questions = json.loads(Path("eval/questions.json").read_text(encoding="utf-8"))
    database_url = os.environ.get("DATABASE_URL", "dbname=news")
    model = SentenceTransformer(EMBEDDING_MODEL)
    names = ["vetor", "palavra", "híbrida"]
    totals = {name: {5: 0.0, 20: 0.0} for name in names}

    with psycopg.connect(database_url) as conn:
        register_vector(conn)
        print("Recall@5 por pergunta\nvetor  palavra  híbrida")
        for item in questions:
            question = item["question"]
            relevant = load_relevant_ids(conn, item["relevant"])
            results = {
                "vetor": search_by_meaning(conn, model, question, k=20),
                "palavra": search_by_word(conn, question, k=20),
                "híbrida": search_hybrid(conn, model, question, k=20),
            }
            for name in names:
                for k in (5, 20):
                    totals[name][k] += recall_at_k(results[name], relevant, k)
            row = [f"{recall_at_k(results[name], relevant, 5):.2f}" for name in names]
            print(f"{row[0]:<7}{row[1]:<9}{row[2]:<9}{question}")

    print(f"\n{'busca':<10}{'Recall@5':<10}Recall@20")
    for name in names:
        print(f"{name:<10}{totals[name][5] / len(questions):<10.2f}{totals[name][20] / len(questions):.2f}")


if __name__ == "__main__":
    main()