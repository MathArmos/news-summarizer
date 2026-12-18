"""P1 v0: lê notícias de um CSV, resume cada uma com o Claude e salva outro CSV."""
from pathlib import Path

import anthropic
import pandas as pd

MODEL = "claude-haiku-5-5"


def load_articles(path: Path) -> pd.DataFrame:
    """Lê o CSV e confere se as colunas title e text existem."""
    df = pd.read_csv(path)

    for column in ["title", "text"]:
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


def run(input_path: Path, output_path: Path, client: anthropic.Anthropic | None = None) -> None:
    """Lê as notícias, resume cada uma e salva o CSV com a coluna summary."""
    # 1. usar o cliente recebido ou, se não veio nenhum, criar o cliente real
    if client is None:
        client = anthropic.Anthropic()
    # 2. carregar as notícias
    df = load_articles(input_path)
    # 3. criar uma lista vazia para os resumos
    resumos = []
    # 4. para cada notícia: mostrar o progresso, montar o prompt, resumir e guardar
    for i in range(len(df)):
        noticia = df.iloc[i]
        print(f"Resumindo {i + 1} de {len(df)}: {noticia['title']}")
        prompt = build_prompt(noticia["title"], noticia["text"])
        resumo = summarize(client, prompt)
        resumos.append(resumo)
    # 5. gravar a coluna summary
    df["summary"] = resumos
    # 6. salvar o CSV
    df.to_csv(output_path, index=False)
    print(f"Pronto: {len(resumos)} resumos salvos em {output_path}")   
