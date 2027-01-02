"""Página para perguntar às notícias e ver a resposta do Claude com as fontes."""
import os

import anthropic
import psycopg
import streamlit as st
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from news_summarizer.ask import build_question_prompt, load_sources
from news_summarizer.index import EMBEDDING_MODEL
from news_summarizer.search import search_hybrid
from news_summarizer.summarizer import summarize


@st.cache_resource
def load_model() -> SentenceTransformer:
    """Carrega o modelo de embeddings uma vez só e guarda na memória."""
    return SentenceTransformer(EMBEDDING_MODEL)


def escape(text: str) -> str:
    """Protege o cifrão, que o Streamlit leria como início de fórmula matemática."""
    return text.replace("$", "\\$")


st.title("Pergunte às notícias")
st.caption("Respostas do Claude com base em notícias da Agência Brasil")

with st.form("pergunta"):
    question = st.text_input("Sua pergunta", placeholder="Quem é o novo técnico do Botafogo?")
    sent = st.form_submit_button("Perguntar")

if sent and question.strip():
    with st.spinner("Buscando nas notícias..."):
        database_url = os.environ.get("DATABASE_URL", "dbname=news")
        with psycopg.connect(database_url) as conn:
            register_vector(conn)
            sources = load_sources(conn, search_hybrid(conn, load_model(), question))
        answer = summarize(anthropic.Anthropic(), build_question_prompt(question, sources))

    st.markdown(escape(answer))

    cited = [(number, source) for number, source in enumerate(sources, start=1) if f"[{number}]" in answer]
    if cited:
        st.subheader("Fontes")
    for number, source in cited:
        with st.expander(f"[{number}] {escape(source['title'])} ({source['date']})"):
            st.markdown(escape(source["text"]))
            st.link_button("Abrir a notícia", source["url"])