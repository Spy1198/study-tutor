import json
from pathlib import Path

from evaluate import answer_scores, make_report, search_scores

QUESTIONS = [
    {"question": "Which way does diode current flow?", "answerable": True,
     "file": "de.pdf", "page": 7, "checked": False},
    {"question": "What does the cell nucleus store?", "answerable": True,
     "file": "bio.pdf", "page": 1, "checked": False},  # wrong page on purpose
    {"question": "Who invented pizza?", "answerable": False,
     "file": None, "page": None, "checked": False},
]


def fake_model(messages):
    return "Not in your notes." if "pizza" in messages[1]["content"] else "Yes [1]."


def test_search_scores(index):
    assert search_scores(QUESTIONS[:1], index, "combined") == (1, 1)
    # Page 1 is not the best match for the nucleus question, but it is in the top 5.
    assert search_scores(QUESTIONS[1:2], index, "embedding") == (0, 1)


def test_answer_scores(index):
    assert answer_scores(QUESTIONS, index, fake_model, rewrite=False) == {
        "refused correctly": 1, "refused wrongly": 0,
        "right page in top 5": 2, "cited the right page": 1}


def test_report_says_when_answers_are_not_measured(index):
    report = make_report(QUESTIONS, index, None)
    assert "Checked by hand: 0 of 3." in report
    assert "not measured" in report


def test_report_compares_with_and_without_rewriting(index):
    report = make_report(QUESTIONS, index, fake_model)
    assert "| refused correctly | 1/1 (100%) | 1/1 (100%) |" in report


def test_questions_file():
    questions = json.loads(Path("questions.json").read_text())
    assert len(questions) == 30
    answerable = [q for q in questions if q["answerable"]]
    assert len(answerable) == 25
    assert all(q["file"].endswith(".pdf") and q["page"] >= 1 for q in answerable)
    assert all(isinstance(q["checked"], bool) for q in questions)
