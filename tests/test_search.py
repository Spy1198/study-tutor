import math

import numpy as np
import pytest

from conftest import CHUNKS, fake_embed
from search import BM25, build_index, combine, load_index, normalize, ranking, tokenize


def test_tokenize():
    assert tokenize("What is the Cell-Membrane?") == ["cell", "membrane"]
    assert tokenize("ribosomes") == tokenize("ribosome")


def test_bm25_matches_a_hand_calculation():
    # Two chunks of average length, word in one of them, once: tf part is 1.
    scores = BM25(["diode x", "cell y"]).scores("diode")
    assert scores[0] == pytest.approx(math.log(1 + 1.5 / 1.5))
    assert scores[1] == 0


def test_bm25_prefers_rare_words_and_short_chunks():
    bm25 = BM25(["cell cell diode", "cell", "cell one two three four five six"])
    assert bm25.idf("diode") > bm25.idf("cell")
    scores = bm25.scores("cell")
    assert scores[1] > scores[2]


def test_bm25_unknown_word_scores_zero():
    assert BM25(["cell", "diode"]).scores("pizza").tolist() == [0, 0]


def test_normalize_makes_dot_product_the_cosine():
    a, b = normalize([[3, 4], [4, 3]])
    assert a @ a == pytest.approx(1)
    assert a @ b == pytest.approx(24 / 25)


def test_combine_adds_one_over_k_plus_rank():
    # With k = 1: rank 1 gives 1/2, rank 2 gives 1/3, rank 3 gives 1/4.
    totals = combine([[0, 1, 2], [2, 1, 0]], chunk_count=3, k=1)
    assert totals[0] == pytest.approx(1 / 2 + 1 / 4)
    assert totals[1] == pytest.approx(1 / 3 + 1 / 3)


def test_chunks_without_a_match_get_no_rank():
    # Otherwise unrelated chunks would earn points just for their position.
    assert ranking(np.array([0.1, 0.9, 0.0, 0.5])) == [1, 3, 0]
    assert combine([[1]], chunk_count=3)[0] == 0


@pytest.mark.parametrize("method", ["keyword", "embedding", "combined"])
def test_search_finds_the_right_page(index, method):
    best = index.search("diode current", method=method, top=2)
    assert (best[0]["file"], best[0]["page"]) == ("de.pdf", 7)
    assert 0 < best[0]["similarity"] <= 1.0001


def test_save_and_load_index(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_index(fake_embed, tmp_path)
    build_index(CHUNKS, fake_embed, tmp_path)
    loaded = load_index(fake_embed, tmp_path)
    assert loaded.chunks == CHUNKS
    assert loaded.search("nucleus")[0]["page"] == 2
