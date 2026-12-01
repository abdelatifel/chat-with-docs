import numpy as np
import pytest

from docqa.answer import build_messages, cited_pages, source_line
from docqa.ingest import Chunk, chunk_pages
from docqa.retrieve import VectorIndex

VOCAB = ["cat", "dog", "rain", "sun", "price", "contract"]


def bag_of_words(texts):
    """A tiny stand-in for a real embedding model, so tests run without downloads."""
    return np.array([[t.lower().split().count(w) for w in VOCAB] for t in texts], dtype=float) + 1e-3


def test_chunks_overlap_and_keep_page_numbers():
    words = " ".join(f"w{i}" for i in range(100))
    chunks = chunk_pages([(3, words)], size=40, overlap=10)
    assert all(c.page == 3 for c in chunks)
    assert chunks[0].text.split()[-10:] == chunks[1].text.split()[:10]
    covered = set(w for c in chunks for w in c.text.split())
    assert covered == set(words.split())


def test_short_page_gives_one_chunk():
    assert chunk_pages([(1, "just a few words")], size=40, overlap=10) == [Chunk("just a few words", 1)]


def test_bad_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_pages([(1, "x")], size=10, overlap=10)


def test_search_finds_the_right_page():
    chunks = [Chunk("the cat and the dog", 1), Chunk("rain and sun today", 2), Chunk("contract price terms", 5)]
    index = VectorIndex(chunks, bag_of_words)
    best, score = index.search("what is the contract price", k=1)[0]
    assert best.page == 5 and score > 0.5


def test_citations_map_to_pages_and_ignore_bad_numbers():
    hits = [(Chunk("a", 4), 0.9), (Chunk("b", 7), 0.8)]
    assert cited_pages("Yes [2], and also [1]. See [2] and [9].", hits) == [7, 4]


def test_prompt_contains_numbered_sources_with_pages():
    msgs = build_messages("why?", [(Chunk("because", 12), 0.9)])
    assert "[1] (page 12) because" in msgs[1]["content"]


def test_source_line_prefers_citations():
    hits = [(Chunk("a", 4), 0.9), (Chunk("b", 7), 0.8)]
    assert source_line("It is X [2].", hits) == "Source pages: 7"


def test_source_line_falls_back_to_retrieved_pages():
    hits = [(Chunk("a", 9), 0.9), (Chunk("b", 4), 0.8), (Chunk("c", 9), 0.7)]
    assert source_line("GOVERN, MAP, MEASURE, and MANAGE.", hits) == "Based on passages from pages: 4, 9"


def test_source_line_empty_when_not_found():
    hits = [(Chunk("a", 4), 0.9)]
    assert source_line("I could not find this information in the given text.", hits) == ""
    assert source_line("I couldn't find it in the document.", hits) == ""
