"""Part 6: the web page. Run `uv run streamlit run app.py`."""

import streamlit as st

from answer import answer, load_model, page_label
from quiz import is_correct, make_quiz_question
from search import load_embedder, load_index


@st.cache_resource  # load these once, not on every click
def load_everything():
    return load_index(load_embedder()), load_model()


def show_sources(hits):
    for hit in hits:
        with st.expander(page_label(hit)):
            st.text(hit["text"])  # plain text, so nothing in a PDF is run as Markdown


def ask_page(index, model):
    question = st.text_input("Your question")
    if not question:
        return
    if model is None:
        st.info("No GROQ_API_KEY found, so there is no written answer. These pages match best.")
        show_sources(index.search(question))
        return
    try:
        result = answer(question, index, model)
    except Exception as error:  # no internet, or the daily limit is used up
        st.error(f"Groq did not answer: {error}")
        return
    st.write(result["answer"])
    if result["cited"]:
        st.subheader("Sources")
        show_sources(result["cited"])


def quiz_page(index):
    file = st.selectbox("File", sorted({chunk["file"] for chunk in index.chunks}))
    # Streamlit reruns this script on every click, so the question is kept in session_state.
    if st.button("New question") or st.session_state.get("quiz_file") != file:
        st.session_state.quiz_file = file
        st.session_state.quiz = make_quiz_question(index, file)
        st.session_state.guess = ""
    quiz = st.session_state.quiz
    if quiz is None:
        st.info("This file has no full sentences to make a question from.")
        return
    st.text(quiz["question"])
    guess = st.text_input("Missing word", key="guess")
    if guess:
        source = f"{quiz['answer']} ({file}, p. {quiz['page']})"
        if is_correct(guess, quiz):
            st.success(f"Correct: {source}")
        else:
            st.error(f"Not quite. The word is: {source}")


st.title("Study tutor")
try:
    note_index, groq_model = load_everything()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

ask_tab, quiz_tab = st.tabs(["Ask", "Quiz"])
with ask_tab:
    ask_page(note_index, groq_model)
with quiz_tab:
    quiz_page(note_index)
