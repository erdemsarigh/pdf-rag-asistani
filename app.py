"""Kullanıcı ekranı. Çalıştırma: streamlit run app.py"""

import anthropic
import streamlit as st

from rag import config
from rag.assistant import Answer, Assistant, Turn, explain_error
from rag.embedder import Embedder
from rag.index import DocumentIndex, SyncReport

st.set_page_config(page_title="Belge Asistanı", page_icon=":material/menu_book:")


@st.cache_resource(show_spinner="Belgeler hazırlanıyor. İlk açılışta dil modeli de indirilir.")
def load_index() -> tuple[DocumentIndex, SyncReport]:
    """Bir kez çalışır; bütün kullanıcılar aynı indeksi paylaşır."""
    config.DOCS_DIR.mkdir(parents=True, exist_ok=True)
    index = DocumentIndex(Embedder())
    return index, index.sync()


@st.cache_resource
def load_assistant() -> Assistant:
    return Assistant(load_index()[0])


def show_sources(answer: Answer) -> None:
    if not answer.sources:
        return
    with st.expander(f"Kaynaklar ({len(answer.sources)})"):
        for number, passage in enumerate(answer.sources, start=1):
            st.markdown(f"**[{number}]** `{passage.label}`")
            st.text(passage.text)


_, report = load_index()

with st.sidebar:
    st.header("Belgeler")
    if st.button("Klasörü yeniden tara"):
        load_index.clear()
        load_assistant.clear()
        st.rerun()
    for name in sorted(report.added + report.unchanged):
        st.markdown(f"`{name}`")
    for name, problem in report.problems.items():
        st.warning(f"{name}: {problem}")
    if st.button("Yeni sohbet"):
        st.session_state.chat = []

st.title("Belge Asistanı")
st.caption(f"Konu: {config.TOPIC}. Cevaplar yalnızca klasördeki belgelere dayanır.")

chat: list[tuple[str, Answer]] = st.session_state.setdefault("chat", [])
for past_question, past_answer in chat:
    st.chat_message("user").write(past_question)
    with st.chat_message("assistant"):
        st.write(past_answer.text)
        show_sources(past_answer)

if question := st.chat_input("Sorunuzu yazın"):
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        answer = Answer()
        history = [Turn(past, reply.text) for past, reply in chat]
        try:
            with st.spinner("Belgelerde aranıyor"):
                stream = load_assistant().stream(question, history, answer)
                first_piece = next(stream, "")
            st.write_stream(piece for part in ([first_piece], stream) for piece in part)
        except anthropic.AnthropicError as error:
            st.error(explain_error(error))
        else:
            show_sources(answer)
            chat.append((question, answer))
