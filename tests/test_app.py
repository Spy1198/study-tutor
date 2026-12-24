import random

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import answer
import search
from conftest import fake_embed
from quiz import is_correct, key_word, make_quiz_question
from search import BM25, Index, normalize

CHUNKS = [
    {"file": "bio.pdf", "page": 3,
     "text": "Every cell has a membrane that controls what can enter it. Too short."},
    {"file": "de.pdf", "page": 7, "text": "Diode"},
]


@pytest.fixture
def quiz_index():
    return Index(CHUNKS, normalize(fake_embed([chunk["text"] for chunk in CHUNKS])), fake_embed)


def test_quiz_hides_a_word_and_keeps_the_page(quiz_index):
    quiz = make_quiz_question(quiz_index, "bio.pdf", random.Random(1))
    assert quiz["page"] == 3
    assert "_____" in quiz["question"]
    assert quiz["answer"] not in quiz["question"]
    assert quiz["question"].replace("_____", quiz["answer"]) in CHUNKS[0]["text"]


def test_key_word_is_common_in_the_file_but_rare_elsewhere():
    bm25 = BM25(["diode works", "diode today", "works today", "works again", "works well"])
    file_counts = {"diode": 2, "work": 1, "today": 1}
    assert key_word("Which diode works today?", bm25, file_counts) == "diode"


def test_quiz_without_sentences(quiz_index):
    assert make_quiz_question(quiz_index, "de.pdf") is None


def test_quiz_accepts_capitals_and_plurals():
    assert is_correct(" Membranes ", {"answer": "membrane"})
    assert not is_correct("nucleus", {"answer": "membrane"})


def run_app(monkeypatch, quiz_index, model):
    """Run the real page, with a fake index and a fake model."""
    st.cache_resource.clear()
    monkeypatch.setattr(search, "load_embedder", lambda: None)
    monkeypatch.setattr(search, "load_index", lambda embed: quiz_index)
    monkeypatch.setattr(answer, "load_model", lambda: model)
    return AppTest.from_file("../app.py").run()


def test_app_shows_the_answer_and_its_source(monkeypatch, quiz_index):
    app = run_app(monkeypatch, quiz_index, lambda messages: "The membrane [1].")
    app.text_input[0].input("What controls what enters a cell?").run()
    assert not app.exception
    assert app.markdown[0].value == "The membrane (bio.pdf, p. 3)."
    assert app.expander[0].label == "bio.pdf, p. 3"


def test_app_works_without_a_key(monkeypatch, quiz_index):
    app = run_app(monkeypatch, quiz_index, None)
    app.text_input[0].input("cell membrane").run()
    assert not app.exception
    assert "No GROQ_API_KEY" in app.info[0].value


def test_app_quiz(monkeypatch, quiz_index):
    app = run_app(monkeypatch, quiz_index, None)
    app.text_input(key="guess").input("wrong").run()
    assert "Not quite" in app.error[0].value
    app.text_input(key="guess").input(app.session_state.quiz["answer"]).run()
    assert "Correct" in app.success[0].value
    app.button[0].click().run()
    assert app.text_input(key="guess").value == ""
    assert not app.exception
