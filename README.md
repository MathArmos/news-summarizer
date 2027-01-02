# news-summarizer

[![CI](https://github.com/MathArmos/news-summarizer/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MathArmos/news-summarizer/actions/workflows/ci.yml)

Lê notícias de um CSV, resume cada uma com o Claude e grava as notícias e os resumos no PostgreSQL.

Também responde a perguntas sobre as notícias (RAG), com busca híbrida no PostgreSQL + pgvector e respostas que citam a fonte.

## Como usar

```bash
uv run python -m news_summarizer.feed    # baixa as notícias
uv run python -m news_summarizer.index   # corta em chunks e gera os embeddings
uv run streamlit run app.py --server.address localhost
```

## Avaliação

15 perguntas com os chunks certos marcados à mão (`eval/questions.json`).

| Busca | Recall@5 | Recall@20 |
|---|---|---|
| Vetor | 0,67 | **0,93** |
| Palavra (BM25) | 0,72 | 0,82 |
| Híbrida (RRF) | **0,76** | 0,89 |

Respostas do Claude com a busca híbrida: respondeu 12 de 15, citou a fonte certa em 12 de 12 e foi fiel aos trechos em 12 de 12. Nas 3 sem resposta, o chunk certo não chegou entre os 5 primeiros.

```bash
uv run python -m news_summarizer.evaluate           # mede a busca
uv run python -m news_summarizer.evaluate_answers   # mede as respostas
```