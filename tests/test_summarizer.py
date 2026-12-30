import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import psycopg
import pytest

from news_summarizer.db import load_summaries
from news_summarizer.summarizer import build_prompt, load_articles, run, summarize

@pytest.fixture
def claude_falso():
    """Claude falso: o create devolve um bloco thinking e um bloco text com espaços nas pontas."""
    resposta = SimpleNamespace(
        stop_reason="end_turn",
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text="  Resumo falso.   "),
        ],
    )
    client = MagicMock()
    client.messages.create.return_value = resposta
    return client

@pytest.fixture
def conn():
    """Conexão com o banco de teste, com as tabelas criadas e vazias."""
    database_url = os.environ.get("TEST_DATABASE_URL", "dbname=news_test")
    with psycopg.connect(database_url) as conn:
        conn.execute(Path("schema.sql").read_bytes())
        conn.execute("TRUNCATE articles, summaries, chunks RESTART IDENTITY")
        conn.commit()
        yield conn


def test_build_prompt_titulo_e_texto_aparecem_entre_tags():
    # 1. guardar um título inventado na variável title e um texto inventado na variável text
    title = "Chuva forte alaga ruas de Curitiba"
    text = "A chuva de terça-feira deixou 12 bairros sem energia."
    # 2. chamar build_prompt(title, text) e guardar o resultado na variável prompt
    prompt = build_prompt(title, text)
    # 3. assert: title está dentro de prompt
    assert title in prompt
    # 4. assert: text está dentro de prompt
    assert text in prompt
    # 5. assert: "<noticia>" está dentro de prompt; outro assert para "</noticia>"
    assert "<noticia>" in prompt
    assert "</noticia>" in prompt


def test_load_articles_csv_valido_uma_linha_por_noticia(tmp_path):
    # 1. montar o caminho de um arquivo CSV dentro da pasta temporária
    caminho = tmp_path / "articles.csv"
    # 2. escrever no arquivo um CSV pequeno: cabeçalho + 2 notícias
    caminho.write_text(
        "title,source,url,text\n"
        "Chuva em Curitiba,Teste,https://exemplo.com/chuva,Choveu 80 mm.\n"
        "Calor em Recife,Teste,https://exemplo.com/calor,Fez 35 graus.\n"
    )
    df = load_articles(caminho)
    assert len(df) == 2
    assert df.iloc[0]["title"] == "Chuva em Curitiba"


def test_load_articles_sem_coluna_text_levanta_value_error(tmp_path):
    caminho = tmp_path / "articles.csv"
    caminho.write_text("title\nChuva em Curitiba\n")
    with pytest.raises(ValueError):
        load_articles(caminho)


def test_summarize_com_thinking_devolve_so_o_texto_sem_espacos(claude_falso):
    # 1. chamar a summarize com o Claude falso
    resumo = summarize(claude_falso, "prompt de teste")
    # 2. conferir o texto e que houve UMA chamada
    assert resumo == "Resumo falso."
    claude_falso.messages.create.assert_called_once()


def test_summarize_claude_recusa_levanta_runtime_error(claude_falso):
    resposta = SimpleNamespace(stop_reason="refusal", stop_details=None, content=[])
    claude_falso.messages.create.return_value = resposta
    with pytest.raises(RuntimeError):
        summarize(claude_falso, "prompt de teste")


def test_run_duas_noticias_cada_resumo_na_sua_linha(tmp_path, claude_falso, conn):
    # 1. arquivo temporário: o CSV de entrada
    entrada = tmp_path / "articles.csv"
    entrada.write_text(
        "title,source,url,text\n"
        "Chuva em Curitiba,Teste,https://exemplo.com/chuva,Choveu 80 mm.\n"
        "Calor em Recife,Teste,https://exemplo.com/calor,Fez 35 graus.\n"
    )
    # 2. Claude falso: a 1ª chamada devolve o resumo da chuva e a 2ª, o do calor
    resposta_chuva = SimpleNamespace(
        stop_reason="end_turn",
        content=[SimpleNamespace(type="text", text="Resumo da chuva.")],
    )
    resposta_calor = SimpleNamespace(
        stop_reason="end_turn",
        content=[SimpleNamespace(type="text", text="Resumo do calor.")],
    )
    claude_falso.messages.create.side_effect = [resposta_chuva, resposta_calor]
    # 3. rodar o pipeline inteiro com o Claude falso e o banco de teste
    run(entrada, conn, client=claude_falso)
    # 4. ler do banco e conferir cada resumo com a sua notícia
    assert load_summaries(conn) == [
        ("Chuva em Curitiba", "Resumo da chuva."),
        ("Calor em Recife", "Resumo do calor."),
    ]
    # 5. conferir que houve uma chamada ao Claude por notícia
    assert claude_falso.messages.create.call_count == 2
    # 6. conferir que o texto de cada notícia chegou ao Claude
    chamadas = claude_falso.messages.create.call_args_list
    assert "Choveu 80 mm." in chamadas[0].kwargs["messages"][0]["content"]
    assert "Fez 35 graus." in chamadas[1].kwargs["messages"][0]["content"]