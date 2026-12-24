"""P1: lê notícias de um CSV, resume cada uma com o Claude e grava no Postgres."""
from pathlib import Path

import anthropic
import pandas as pd
import psycopg

from news_summarizer.db import save_article, save_summary

MODEL = "claude-haiku-5-5"


def load_articles(path: Path) -> pd.DataFrame:
    """Lê o CSV e confere se as colunas title, source, url e text existem."""
    df = pd.read_csv(path)

    for column in ["title", "source", "url", "text"]:
        if column not in df.columns:
            raise ValueError(f"A coluna {column} não existe no CSV.")

    return df


def build_prompt(title: str, text: str) -> str:
    """Monta o pedido de resumo de uma notícia."""

    return f"""Resuma a notícia abaixo em português do Brasil.
Escreva exatamente 3 frases.
Use só fatos que estão no texto da notícia, sem acrescentar informação de fora nem opinião.
Responda só com o resumo, sem título nem introdução.

<noticia>
Título: {title}
{text}
</noticia>"""


def summarize(client: anthropic.Anthropic, prompt: str) -> str:
    """Faz UMA chamada ao modelo e devolve só o texto do resumo."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=16000,
        output_config={"effort": "low"},
        messages=[
            {"role": "user", "content": prompt}
        ],
    )
    if response.stop_reason == "refusal":
        raise RuntimeError(f"O modelo recusou o pedido: {response.stop_details}")

    resumo = ""
    for block in response.content:
        if block.type == "text":
            resumo += block.text
    return resumo.strip()


def run(input_path: Path, conn: psycopg.Connection, client: anthropic.Anthropic | None = None) -> None:
    """Lê as notícias do CSV, resume cada uma e grava notícia e resumo no Postgres."""
    # 1. usar o cliente recebido ou, se não veio nenhum, criar o cliente real
    if client is None:
        client = anthropic.Anthropic()
    # 2. carregar as notícias
    df = load_articles(input_path)
    # 3. para cada notícia: mostrar o progresso, resumir, gravar e confirmar
    for i in range(len(df)):
        noticia = df.iloc[i]
        print(f"Resumindo {i + 1} de {len(df)}: {noticia['title']}")
        prompt = build_prompt(noticia["title"], noticia["text"])
        resumo = summarize(client, prompt)
        article_id = save_article(conn, noticia["title"], noticia["source"], noticia["url"], noticia["text"])
        save_summary(conn, article_id, resumo, MODEL)
        conn.commit()
    print(f"Pronto: {len(df)} resumos gravados no Postgres")
