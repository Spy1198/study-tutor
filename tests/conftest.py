"""Shared test helpers. The fake embedder replaces the real model."""

import numpy as np
import pytest

from search import Index, normalize, tokenize

VOCABULARY = tokenize("cell membrane nucleus diode current voltage resistor")

CHUNKS = [
    {"file": "bio.pdf", "page": 1, "text": "The cell membrane surrounds the cell."},
    {"file": "bio.pdf", "page": 2, "text": "The nucleus stores DNA."},
    {"file": "de.pdf", "page": 7, "text": "A diode lets current flow one way."},
    {"file": "de.pdf", "page": 8, "text": "Voltage across a resistor follows Ohm's law."},
]


def fake_embed(texts):
    """Count the vocabulary words. The last number is 1 if there are none."""
    vectors = []
    for text in texts:
        words = tokenize(text)
        counts = [words.count(word) for word in VOCABULARY]
        vectors.append(counts + [0 if any(counts) else 1])
    return np.array(vectors)


@pytest.fixture
def index():
    vectors = normalize(fake_embed([chunk["text"] for chunk in CHUNKS]))
    return Index(CHUNKS, vectors, fake_embed)
