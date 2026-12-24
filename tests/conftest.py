"""Shared test helpers. The fake embedder replaces the real model."""

import numpy as np
import pytest

from search import Index, normalize, tokenize

VOCABULARY = ["cell", "membrane", "nucleus", "diode", "current", "voltage", "resistor"]

CHUNKS = [
    {"file": "bio.pdf", "page": 1, "text": "The cell membrane surrounds the cell."},
    {"file": "bio.pdf", "page": 2, "text": "The nucleus stores DNA."},
    {"file": "de.pdf", "page": 7, "text": "A diode lets current flow one way."},
    {"file": "de.pdf", "page": 8, "text": "Voltage across a resistor follows Ohm's law."},
]


def fake_embed(texts):
    """Count the vocabulary words. The small constant avoids an all-zero vector."""
    return np.array([[tokenize(text).count(word) + 0.01 for word in VOCABULARY] for text in texts])


@pytest.fixture
def index():
    vectors = normalize(fake_embed([chunk["text"] for chunk in CHUNKS]))
    return Index(CHUNKS, vectors, fake_embed)
