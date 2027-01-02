"""Avalia as respostas do Claude: cita a fonte certa? diz só o que está nos trechos?"""
import json
import os
import re
from pathlib import Path

import anthropic
import psycopg
from pgvector.psycopg import register_vector
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from news_summarizer.ask import build_question_prompt, load_sources
from news_summarizer.evaluate import load_relevant_ids
from news_summarizer.index import EMBEDDING_MODEL
from news_summarizer.search import search_hybrid
from news_summarizer.summarizer import MODEL, summarize

NOT_FOUND = "Não encontrei nas notícias"


class Verdict(BaseModel):
    """O que o juiz devolve: o motivo e a decisão."""

    reason: str
    supported: bool


def judge(client: anthropic.Anthropic, sources: list[dict[str, str]], answer: str) -> Verdict:
    """Pede ao Claude para conferir se tudo que a resposta diz está nos trechos."""
    excerpts = "\n\n".join(
        f"[{number}] {source['title']} ({source['date']})\n{source['text']}"
        for number, source in enumerate(sources, start=1)
    )
    response = client.messages.parse(
        model=MODEL,
        max_tokens=16000,
        output_config={"effort": "low"},
        output_format=Verdict,
        messages=[
            {
                "role": "user",
                "content": f"""Confira se a resposta diz só o que está nos trechos.

<trechos>
{excerpts}
</trechos>

<resposta>
{answer}
</resposta>

Em reason, explique em uma frase. Se algo não está nos trechos, diga o quê.
Em supported, use true se todas as informações da resposta estão nos trechos e false se alguma não está.
Julgue só pelos trechos, não pelo que você sabe sobre o assunto.""",
            }
        ],
    )
    if response.parsed_output is None:
        raise RuntimeError(f"O juiz não devolveu uma decisão: {response.stop_reason}")
    return response.parsed_output 
    
def cited_ids(answer: str, ids: list[int]) -> list[int]:
    """Troca cada citação [n] da resposta pelo id do chunk que estava na posição n."""
    numbers = {int(number) for number in re.findall(r"\[(\d+)\]", answer)}
    return [chunk_id for number, chunk_id in enumerate(ids, start=1) if number in numbers]


def main() -> None:
    questions = json.loads(Path("eval/questions.json").read_text(encoding="utf-8"))
    database_url = os.environ.get("DATABASE_URL", "dbname=news")
    model = SentenceTransformer(EMBEDDING_MODEL)
    client = anthropic.Anthropic()
    answered = cited = supported = 0

    with psycopg.connect(database_url) as conn:
        register_vector(conn)
        for item in questions:
            relevant = load_relevant_ids(conn, item["relevant"])
            ids = search_hybrid(conn, model, item["question"])
            sources = load_sources(conn, ids)
            arrived = any(chunk_id in relevant for chunk_id in ids)
            answer = summarize(client, build_question_prompt(item["question"], sources))

            print(f"\n{item['question']}")
            print(f"  chunk certo chegou: {'sim' if arrived else 'não'}")
            print(f"  resposta: {answer}")
            if NOT_FOUND in answer:
                continue

            right_source = any(chunk_id in relevant for chunk_id in cited_ids(answer, ids))
            verdict = judge(client, sources, answer)
            answered += 1
            cited += right_source
            supported += verdict.supported
            print(f"  citou a fonte certa: {'sim' if right_source else 'não'}")
            print(f"  só diz o que está nos trechos: {'sim' if verdict.supported else 'não'} ({verdict.reason})")

    print(f"\nRespondeu: {answered} de {len(questions)}")
    print(f"Citou a fonte certa: {cited} de {answered}")
    print(f"Só diz o que está nos trechos: {supported} de {answered}")


if __name__ == "__main__":
    main()