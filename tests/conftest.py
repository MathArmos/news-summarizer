import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import psycopg
import pytest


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