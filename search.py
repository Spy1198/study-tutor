"""Part 2: find the chunks that best match a question.

Three ways to search:
  keyword   - BM25, implemented from scratch: rewards chunks that share rare words with the question
  embedding - a small model turns text into vectors; similar meaning = similar direction
  combined  - merges the two rankings

Run `uv run search.py` to build the index from the PDFs in notes/.
"""

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from read_notes import load_notes

INDEX_DIR = Path("index")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # about 90 MB, fine on a CPU
# The method used for answers. On my questions "embedding" did best (results.md).
DEFAULT_METHOD = "embedding"

# Words so common that matching them says nothing about the topic.
STOP_WORDS = set("a an and are as at be by do does for from how in is it of on or "
                 "that the this to what when which why with".split())


def tokenize(text):
    """Turn text into lowercase words, without stop words and without a plural "s".

    The "s" rule is crude ("gas" stays, "glass" becomes "glas"), but questions and
    notes get the same treatment, so "ribosome" matches "ribosomes".
    """
    words = [word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOP_WORDS]
    return [word[:-1] if len(word) > 3 and word.endswith("s") else word for word in words]


class BM25:
    """Keyword search. For each question word, a chunk scores higher when:
    - the word is rare in the notes (idf),
    - the word appears several times in the chunk, with less gain each time (k1),
    - the chunk is short, because long chunks match more words by luck (b).
    """

    def __init__(self, texts, k1=1.5, b=0.75):  # the usual textbook values
        self.k1, self.b = k1, b
        self.word_counts = [Counter(tokenize(text)) for text in texts]
        self.lengths = [sum(counts.values()) for counts in self.word_counts]
        self.average_length = sum(self.lengths) / len(self.lengths)
        # In how many chunks does each word appear?
        self.chunks_with_word = Counter()
        for counts in self.word_counts:
            self.chunks_with_word.update(counts.keys())

    def idf(self, word):
        """How rare a word is: high for rare words, near zero for common ones."""
        n = self.chunks_with_word[word]
        return math.log(1 + (len(self.lengths) - n + 0.5) / (n + 0.5))

    def scores(self, question):
        """Return one score per chunk."""
        result = np.zeros(len(self.lengths))
        for word in tokenize(question):
            for i, counts in enumerate(self.word_counts):
                times = counts[word]
                if times:
                    length_factor = 1 - self.b + self.b * self.lengths[i] / self.average_length
                    result[i] += (self.idf(word) * times * (self.k1 + 1)
                                  / (times + self.k1 * length_factor))
        return result


def load_embedder():
    """Return a function that turns a list of texts into an array of vectors."""
    # Imported here because it is slow, and the tests do not need it.
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    return lambda texts: model.encode(texts)


def normalize(vectors):
    """Make every vector length 1. Then a dot product equals cosine similarity."""
    vectors = np.asarray(vectors, dtype=float)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def ranking(scores):
    """Chunk positions from best score to worst. A score of 0 or less is no match."""
    return [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]


def combine(rankings, chunk_count, k=60):
    """Reciprocal rank fusion: a chunk gets 1 / (k + rank) from each ranking.

    We add ranks and not scores, because BM25 scores and cosine similarities
    are on different scales. k = 60 is the usual value.
    """
    totals = np.zeros(chunk_count)
    for one_ranking in rankings:
        for rank, i in enumerate(one_ranking, start=1):
            totals[i] += 1 / (k + rank)
    return totals


class Index:
    def __init__(self, chunks, vectors, embed):
        self.chunks = chunks
        self.vectors = vectors  # one row per chunk, each of length 1
        self.embed = embed
        self.bm25 = BM25([chunk["text"] for chunk in chunks])

    def search(self, question, method=DEFAULT_METHOD, top=5):
        """Return the best chunks, best first. Each also gets its cosine similarity."""
        similarity = self.vectors @ normalize(self.embed([question]))[0]
        by_embedding = ranking(similarity)
        by_keyword = ranking(self.bm25.scores(question))
        if method == "keyword":
            order = by_keyword
        elif method == "embedding":
            order = by_embedding
        else:
            order = ranking(combine([by_keyword, by_embedding], len(self.chunks)))
        return [{**self.chunks[i], "similarity": float(similarity[i])} for i in order[:top]]


def build_index(chunks, embed, index_dir=INDEX_DIR):
    """Compute the vectors once and save them with the chunks."""
    index_dir = Path(index_dir)
    index_dir.mkdir(exist_ok=True)
    vectors = normalize(embed([chunk["text"] for chunk in chunks]))
    np.save(index_dir / "vectors.npy", vectors)
    (index_dir / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=1))


def load_index(embed, index_dir=INDEX_DIR):
    """Load the saved index. BM25 is only word counts, so it is rebuilt here."""
    index_dir = Path(index_dir)
    if not (index_dir / "vectors.npy").exists():
        raise FileNotFoundError("No index yet. Run: uv run search.py")
    chunks = json.loads((index_dir / "chunks.json").read_text())
    return Index(chunks, np.load(index_dir / "vectors.npy"), embed)


if __name__ == "__main__":
    note_chunks, _ = load_notes()
    if not note_chunks:
        raise SystemExit("No readable PDFs in notes/. Copy your lecture PDFs there first.")
    build_index(note_chunks, load_embedder())
    print(f"Saved {len(note_chunks)} chunks to {INDEX_DIR}/")
