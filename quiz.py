"""Part 6: fill-in-the-blank questions made from one file. Needs no model and no key."""

import random
import re
from collections import Counter

from search import tokenize


def key_word(sentence, bm25, file_counts):
    """Pick the word to hide: common in this file, but rare in the notes overall.

    That is usually a topic word. This score is known as TF-IDF.
    """
    def score(word):
        token = tokenize(word)[0]
        return file_counts[token] * bm25.idf(token)

    # tokenize() gives nothing for stop words, so "which" is never hidden.
    words = [word for word in re.findall(r"\b[A-Za-z]{5,}\b", sentence) if tokenize(word)]
    return max(words, key=score, default=None)


def make_quiz_question(index, file, rng=random):
    """Return {"question", "answer", "page"}, or None if the file has no usable sentence."""
    file_counts = Counter()
    choices = []
    for chunk in index.chunks:
        if chunk["file"] != file:
            continue
        file_counts.update(tokenize(chunk["text"]))
        for sentence in re.split(r"(?<=[.!?])\s+", chunk["text"]):
            # Very short or very long pieces are mostly titles and tables.
            is_sentence = sentence.endswith(".") and not sentence.endswith(("e.g.", "i.e."))
            if is_sentence and 8 <= len(sentence.split()) <= 35:
                choices.append((sentence, chunk["page"]))
    rng.shuffle(choices)
    for sentence, page in choices:
        hidden = key_word(sentence, index.bm25, file_counts)
        if hidden:
            blanked = re.sub(rf"\b{hidden}\b", "_____", sentence, flags=re.IGNORECASE)
            return {"question": blanked, "answer": hidden, "page": page}
    return None


def is_correct(guess, quiz_question):
    """Ignore capitals and a plural "s"."""
    return tokenize(guess) == tokenize(quiz_question["answer"])
