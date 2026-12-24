import os
from pathlib import Path

import psycopg

from news_summarizer.db import load_summaries
from news_summarizer.summarizer import run


def main() -> None:
    database_url = os.environ.get("DATABASE_URL", "dbname=news")
    with psycopg.connect(database_url) as conn:
        run(Path("data/articles.csv"), conn)
        for title, summary in load_summaries(conn):
            print(f"\n{title}\n{summary}")