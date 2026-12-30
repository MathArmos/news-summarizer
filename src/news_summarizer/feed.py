"""Baixa notícias do feed RSS da Agência Brasil e grava no Postgres."""
import os
import time
import urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

import psycopg
from bs4 import BeautifulSoup

from news_summarizer.db import save_article

FEEDS = ["economia", "saude", "esportes"]


def clean_html(html: str) -> str:
    """Tira as tags do HTML e devolve o texto, com um parágrafo por linha."""
    soup = BeautifulSoup(html, "html.parser")
    for h3 in soup.find_all("h3"):
        if "Notícias relacionadas" in h3.get_text():
            links = h3.find_next_sibling("ul")
            if links:
                links.decompose()
            h3.decompose()
    for tag in soup.find_all(["p", "li", "h2", "h3"]):
        tag.append("\n")
    paragraphs = []
    for line in soup.get_text().split("\n"):
        text = " ".join(line.split())
        if text and not text.startswith(">>"):
            paragraphs.append(text)
    return "\n".join(paragraphs)


def download_feed(name: str) -> bytes:
    """Baixa o XML de um feed da Agência Brasil."""
    request = urllib.request.Request(
        f"https://agenciabrasil.ebc.com.br/rss/{name}/feed.xml",
        headers={"User-Agent": "rss-reader/1.0"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def save_feed(conn: psycopg.Connection, xml: bytes) -> int:
    """Grava as notícias de um feed e devolve quantas foram gravadas."""
    items = ET.fromstring(xml).findall("./channel/item")
    for item in items:
        save_article(
            conn,
            title=item.findtext("title", "").strip(),
            source="Agência Brasil",
            url=item.findtext("link", ""),
            text=clean_html(item.findtext("description", "")),
            published_at=parsedate_to_datetime(item.findtext("pubDate", "")),
        )
    conn.commit()
    return len(items)


def main() -> None:
    database_url = os.environ.get("DATABASE_URL", "dbname=news")
    with psycopg.connect(database_url) as conn:
        for name in FEEDS:
            total = save_feed(conn, download_feed(name))
            print(f"{name}: {total} notícias gravadas")
            time.sleep(10)


if __name__ == "__main__":
    main()