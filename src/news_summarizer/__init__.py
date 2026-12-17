from pathlib import Path

from news_summarizer.summarizer import run


def main() -> None:
    run(Path("data/articles.csv"), Path("data/summaries.csv"))