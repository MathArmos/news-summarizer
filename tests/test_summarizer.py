from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from news_summarizer.summarizer import build_prompt, load_articles, run, summarize


def test_build_prompt_inclui_titulo_e_texto():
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


def test_load_articles_le_o_csv(tmp_path):
    # 1. montar o caminho de um arquivo CSV dentro da pasta temporária
    caminho = tmp_path / "articles.csv"
    # 2. escrever no arquivo um CSV pequeno: cabeçalho + 2 notícias
    caminho.write_text("title,text\nChuva em Curitiba,Choveu 80 mm.\nCalor em Recife,Fez 35 graus.\n")
    df = load_articles(caminho)
    assert len(df) == 2
    assert df.iloc[0]["title"] == "Chuva em Curitiba"


def test_load_articles_sem_coluna_levanta_erro(tmp_path):
    caminho = tmp_path / "articles.csv"
    caminho.write_text("title\nChuva em Curitiba\n")
    with pytest.raises(ValueError):
        load_articles(caminho)


def test_summarize_devolve_so_o_texto():
    # 1. montar a resposta falsa: um bloco thinking e depois um bloco text
    resposta = SimpleNamespace(
        stop_reason="end_turn",
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text="  Resumo falso.   "),
        ],
    )
    # 2. criar o cliente falso e dizer o que o create devolve
    client = MagicMock()
    client.messages.create.return_value = resposta
    # 3. chamar a summarize com o cliente falso
    resumo = summarize(client, "prompt de teste")
    # 4. conferir o texto e que houve UMA chamada
    assert resumo == "Resumo falso."
    client.messages.create.assert_called_once()


def test_summarize_recusa_levanta_erro():
    resposta = SimpleNamespace(stop_reason="refusal", stop_details=None, content=[])
    client = MagicMock()
    client.messages.create.return_value = resposta
    with pytest.raises(RuntimeError):
        summarize(client, "prompt de teste")


def test_run_pipeline_completo_com_llm_falso(tmp_path):
    # 1. arquivos temporários: o CSV de entrada e o caminho do CSV de saída
    entrada = tmp_path / "articles.csv"
    saida = tmp_path / "summaries.csv"
    entrada.write_text("title,text\nChuva em Curitiba,Choveu 80 mm.\nCalor em Recife,Fez 35 graus.\n")
    # 2. LLM falso: toda chamada ao create devolve a mesma resposta
    resposta = SimpleNamespace(
        stop_reason="end_turn",
        content=[SimpleNamespace(type="text", text="Resumo falso.")],
    )
    client = MagicMock()
    client.messages.create.return_value = resposta
    # 3. rodar o pipeline inteiro com o cliente falso
    run(entrada, saida, client=client)
    # 4. conferir o CSV de saída: colunas e resumos
    resultado = pd.read_csv(saida)
    assert list(resultado.columns) == ["title", "text", "summary"]
    assert list(resultado["summary"]) == ["Resumo falso.", "Resumo falso."]
    # 5. conferir que houve uma chamada ao LLM por notícia
    assert client.messages.create.call_count == 2
