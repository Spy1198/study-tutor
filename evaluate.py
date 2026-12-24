"""Parts 4 and 5: measure how good the search and the answers are.

Run `uv run evaluate.py`. It writes the tables to results.md.
"""

import json
from pathlib import Path

from groq import APIError

from answer import NOT_FOUND, answer, load_model
from search import load_embedder, load_index

QUESTIONS_FILE = Path("questions.json")
RESULTS_FILE = Path("results.md")
METHODS = ["keyword", "embedding", "combined"]


def is_right_page(hit, question):
    return hit["file"] == question["file"] and hit["page"] == question["page"]


def search_scores(questions, index, method):
    """Count how often the right page is first, and how often it is in the first five."""
    top1 = top5 = 0
    for question in questions:
        hits = index.search(question["question"], method=method, top=5)
        found = [is_right_page(hit, question) for hit in hits]
        top1 += any(found[:1])
        top5 += any(found)
    return top1, top5


def answer_scores(questions, index, model, rewrite):
    """Count correct refusals, wrong refusals and answers that cite the right page."""
    scores = {"refused correctly": 0, "refused wrongly": 0,
              "right page in top 5": 0, "cited the right page": 0}
    for question in questions:
        result = answer(question["question"], index, model, rewrite=rewrite)
        refused = result["answer"] == NOT_FOUND
        if not question["answerable"]:
            scores["refused correctly"] += refused
        else:
            scores["refused wrongly"] += refused
            scores["right page in top 5"] += any(
                is_right_page(hit, question) for hit in result["hits"])
            scores["cited the right page"] += any(
                is_right_page(hit, question) for hit in result["cited"])
    return scores


def share(count, total):
    return f"{count}/{total} ({100 * count / total:.0f}%)"


def make_report(questions, index, model):
    answerable = [question for question in questions if question["answerable"]]
    checked = sum(question["checked"] for question in questions)
    lines = [
        f"{len(questions)} questions, {len(answerable)} of them answerable. "
        f"Checked by hand: {checked} of {len(questions)}.",
        "",
        "| Search | Right page first | Right page in top 5 |",
        "|---|---|---|",
    ]
    for method in METHODS:
        top1, top5 = search_scores(answerable, index, method)
        lines.append(f"| {method} | {share(top1, len(answerable))} | {share(top5, len(answerable))} |")
    lines.append("")

    if model is None:
        lines.append("Answers, refusals and query rewriting: not measured (no GROQ_API_KEY).")
        return "\n".join(lines)

    without = answer_scores(questions, index, model, rewrite=False)
    with_rewrite = answer_scores(questions, index, model, rewrite=True)
    lines += ["| Answers | No rewriting | With rewriting |", "|---|---|---|"]
    for name in without:
        # Only "refused correctly" is about the questions that have no answer.
        total = len(questions) - len(answerable) if name == "refused correctly" else len(answerable)
        lines.append(f"| {name} | {share(without[name], total)} | {share(with_rewrite[name], total)} |")
    return "\n".join(lines)


if __name__ == "__main__":
    all_questions = json.loads(QUESTIONS_FILE.read_text())
    try:
        report = make_report(all_questions, load_index(load_embedder()), load_model())
    except APIError as error:
        # For example the daily limit. The replies so far are saved.
        raise SystemExit(f"Groq stopped answering: {error}\nRun this again later to continue.")
    RESULTS_FILE.write_text(report + "\n")
    print(report)
