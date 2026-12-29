import json
from dataclasses import asdict
from pathlib import Path

import pytest

from docs_agent import search
from docs_agent.keywords import KeywordIndex
from docs_agent.pieces import Piece
from docs_agent.search import SearchIndex, searchable_text

PIECES = [
    Piece("cars.docx", "Report > Results > Age", "Most people were young."),
    Piece("power.pdf", "page 2", "Input Power | < 49 W"),
    Piece("power.pdf", "page 4", "Warranty: 2 year"),
]
WORDS = ["young", "power |", "warranty"]


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Replace the model with one that counts words, and record its calls. No Ollama needed."""
    calls: list[list[str]] = []

    def fake_embed(texts: list[str]) -> list[list[float]]:
        calls.append(texts)
        return [[t.lower().count(w) + 0.01 for w in WORDS] for t in texts]

    monkeypatch.setattr(search, "embed", fake_embed)
    return calls


def save(folder: Path, pieces: list[Piece]) -> tuple[Path, Path]:
    path = folder / "pieces.json"
    path.write_text(json.dumps([asdict(p) for p in pieces]))
    return path, folder / "vectors.npz"


def test_searchable_text_has_prefix_file_and_last_two_headings():
    assert searchable_text(PIECES[0]) == "search_document: cars - Results > Age\nMost people were young."


def test_search_returns_the_closest_piece_first(tmp_path: Path, calls: list[list[str]]):
    results = SearchIndex.load(*save(tmp_path, PIECES)).search(
        "How long is the warranty?", by_meaning=2, by_keyword=0
    )

    assert len(results) == 2
    assert results[0].piece == PIECES[2]
    assert results[0].score > results[1].score
    assert calls[-1] == ["search_query: How long is the warranty?"]


def test_vectors_are_reused_until_the_pieces_change(tmp_path: Path, calls: list[list[str]]):
    SearchIndex.load(*save(tmp_path, PIECES))
    SearchIndex.load(*save(tmp_path, PIECES))
    assert len(calls) == 1

    index = SearchIndex.load(*save(tmp_path, PIECES[:2]))
    assert len(calls) == 2
    assert len(index.vectors) == 2


def test_many_pieces_are_sent_in_batches(tmp_path: Path, calls: list[list[str]]):
    index = SearchIndex.load(*save(tmp_path, PIECES * 30))
    assert [len(c) for c in calls] == [32, 32, 26]
    assert len(index.vectors) == 90


def test_keyword_match_is_added_after_the_closest_meanings(tmp_path: Path, calls: list[list[str]]):
    index = SearchIndex.load(*save(tmp_path, PIECES))
    results = index.search("warranty of the model with < 49 W", by_meaning=1, by_keyword=1)
    assert [r.piece for r in results] == [PIECES[2], PIECES[1]]


def test_no_shared_word_adds_nothing(tmp_path: Path, calls: list[list[str]]):
    index = SearchIndex.load(*save(tmp_path, PIECES))
    assert len(index.search("xyz", by_meaning=1, by_keyword=2)) == 1


def test_rare_words_count_more_than_common_ones():
    scores = KeywordIndex(["the cat and the dog", "the bird", "the B-200"]).scores("the B-200")
    assert scores.argmax() == 2
    assert KeywordIndex([]).scores("cat").size == 0
