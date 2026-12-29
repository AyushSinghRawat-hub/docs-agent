import pytest

from docs_agent.agent import NOT_FOUND, Answer
from docs_agent.evaluate import score
from docs_agent.pieces import Piece

CASE = {"expected": r"\b2 years?", "file": "power.pdf", "locations": ["page 4"]}
NO_ANSWER = {"expected": None, "file": None, "locations": []}
PAGE_4 = {2: Piece("power.pdf", "page 4", "Warranty: 2 year")}
PAGE_1 = {1: Piece("power.pdf", "page 1", "Overview")}


@pytest.mark.parametrize(
    ("case", "answer", "expected"),
    [
        (CASE, Answer("2 years [S2]", PAGE_4), (True, True)),
        (CASE, Answer("2 years [S1]", PAGE_1), (True, False)),
        (CASE, Answer("3 years [S2]", PAGE_4), (False, True)),
        (CASE, Answer(NOT_FOUND), (False, False)),
        (NO_ANSWER, Answer(NOT_FOUND), (True, True)),
        (NO_ANSWER, Answer("2 years [S2]", PAGE_4), (False, False)),
    ],
)
def test_score(case: dict, answer: Answer, expected: tuple[bool, bool]):
    assert score(case, answer) == expected
