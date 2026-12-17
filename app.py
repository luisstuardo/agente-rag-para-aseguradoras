import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from insurance_rag.assistant import get_sources, stream_answer
from insurance_rag.indexing import ROOT, open_index


def show_sources(sources: list[dict]) -> None:
    if sources:
        with st.expander("Fuentes consultadas"):
            for source in sources:
                st.text(source["reference"])
                st.text(source["text"])


def show_error(message: str, error: Exception) -> None:
    status = getattr(error, "status_code", None)
    if status:
        st.error(f"{message} Código de OpenAI {status}.")
    else:
        st.error(f"{message} Error {type(error).__name__}.")


def main() -> None:
    st.set_page_config(page_title="Asistente de pólizas")
    load_dotenv(ROOT / ".env")
    st.title("Asistente de pólizas")
    st.caption("Consulta interna para agentes de seguros. Demo con pólizas de hogar ficticias.")

    try:
        table = open_index()
    except (OSError, RuntimeError, ValueError) as error:
        show_error("No se pudo abrir el índice de las pólizas.", error)
        return

    if table is None:
        st.info("La base documental aún no está disponible. Sigue la sección de mantenimiento del README para prepararla.")
        return
    if not os.getenv("OPENAI_API_KEY"):
        st.info("Configura OPENAI_API_KEY en .env y reinicia Streamlit.")
        return

    if "messages" not in st.session_state:
        st.session_state.messages = []
    messages = st.session_state.messages
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            show_sources(message.get("sources", []))

    if question := st.chat_input("Pregunta por una cobertura, un límite o una exclusión"):
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Buscando en las pólizas…"):
                    sources = get_sources(question, table)
                answer = st.write_stream(stream_answer(OpenAI(), messages, question, sources))
            except (OpenAIError, RuntimeError) as error:
                show_error("No se pudo completar la consulta.", error)
            else:
                show_sources(sources)
                messages.extend(
                    [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer, "sources": sources},
                    ]
                )


if __name__ == "__main__":
    main()
