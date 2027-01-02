from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from pgvector.psycopg import register_vector

from news_summarizer.db import save_article
from news_summarizer.evaluate import load_relevant_ids, recall_at_k
from news_summarizer.evaluate_answers import cited_ids, judge
from news_summarizer.index import index_article, split_text
from news_summarizer.search import rrf, search_by_meaning, search_by_word


def test_split_text_passa_do_limite_comeca_outro_chunk():
    # 3 + 2 palavras cabem no limite de 5; a sexta palavra abre um chunk novo
    text = "um dois três\nquatro cinco\nseis"
    assert split_text(text, max_words=5) == ["um dois três\nquatro cinco", "seis"]


def test_rrf_chunk_nas_duas_listas_fica_em_primeiro():
    # o 2 está em segundo lugar nas duas listas; o 1 e o 4 estão em primeiro em só uma
    assert rrf([[1, 2, 3], [4, 2, 5]], k=3)[0] == 2


def test_recall_at_k_chunk_em_nono_lugar_so_conta_no_k_maior():
    found = [7, 30, 8, 9, 10, 11, 12, 13, 3]
    assert recall_at_k(found, [3, 30], k=5) == 0.5
    assert recall_at_k(found, [3, 30], k=20) == 1.0


def test_cited_ids_resposta_com_citacoes_devolve_os_chunks_citados():
    # [1] é o chunk 140 e [3] é o chunk 30; o 80 não foi citado
    assert cited_ids("A alíquota é de 5% [1][3].", [140, 80, 30]) == [140, 30]


def vetor(posicao):
    """Vetor de 384 números com 1 em uma posição e 0 no resto."""
    numeros = np.zeros(384, dtype=np.float32)
    numeros[posicao] = 1
    return numeros


@pytest.fixture
def noticia(conn):
    """Grava no banco de teste uma notícia cortada em 3 chunks e devolve o id dela."""
    register_vector(conn)
    paragrafos = ["chuva " * 40, "futebol " * 40, "vacina " * 40]
    article_id = save_article(conn, "Notícia de teste", "Teste", "https://exemplo.com/teste", "\n".join(paragrafos))
    modelo_falso = MagicMock()
    modelo_falso.encode.return_value = np.array([vetor(0), vetor(1), vetor(2)])
    index_article(conn, modelo_falso, article_id, "\n".join(paragrafos))
    return article_id


def test_search_by_meaning_vetor_igual_ao_do_chunk_2_traz_o_chunk_2_primeiro(conn, noticia):
    modelo_falso = MagicMock()
    modelo_falso.encode.return_value = vetor(1)
    found = search_by_meaning(conn, modelo_falso, "pergunta de teste")
    assert found[0] == load_relevant_ids(conn, [[noticia, 2]])[0]


def test_search_by_word_palavra_so_no_chunk_3_traz_so_o_chunk_3(conn, noticia):
    assert search_by_word(conn, "Quem tomou a vacina?") == load_relevant_ids(conn, [[noticia, 3]])


def test_load_relevant_ids_chunk_que_nao_existe_levanta_value_error(conn, noticia):
    with pytest.raises(ValueError):
        load_relevant_ids(conn, [[noticia, 99]])


def test_judge_sem_decisao_levanta_runtime_error(claude_falso):
    claude_falso.messages.parse.return_value = SimpleNamespace(parsed_output=None, stop_reason="refusal")
    with pytest.raises(RuntimeError):
        judge(claude_falso, [], "resposta de teste")