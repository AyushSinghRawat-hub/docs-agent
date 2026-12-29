"""Find the pieces that fit a question, by meaning and by keyword.

Run: uv run python -m docs_agent.search "your question"
"""

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from openai import OpenAIError

from docs_agent.config import (
    EMBEDDING_MODEL,
    PIECES_FILE,
    RESULTS_BY_KEYWORD,
    RESULTS_BY_MEANING,
    VECTORS_FILE,
)
from docs_agent.keywords import KeywordIndex
from docs_agent.models import embed
from docs_agent.pieces import Piece

BATCH_SIZE = 32


@dataclass(frozen=True)
class Result:
    """A piece and how close it is to the question. 1 means the same direction, 0 means unrelated."""

    piece: Piece
    score: float


def searchable_text(piece: Piece) -> str:
    """Return the text that represents a piece in the search.

    The file name and the last two headings give context that the text itself often lacks.
    nomic-embed-text expects "search_document: " before documents and "search_query: " before questions.
    """
    headings = " > ".join(piece.location.split(" > ")[-2:])
    return f"search_document: {Path(piece.file).stem} - {headings}\n{piece.text}"


def _vectors(texts: list[str]) -> np.ndarray:
    """Return one vector of length 1 per text, so that a dot product gives the cosine similarity."""
    rows = [row for i in range(0, len(texts), BATCH_SIZE) for row in embed(texts[i : i + BATCH_SIZE])]
    vectors = np.array(rows, dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class SearchIndex:
    """The pieces and their vectors."""

    def __init__(self, pieces: list[Piece], vectors: np.ndarray) -> None:
        self.pieces = pieces
        self.vectors = vectors
        self.keywords = KeywordIndex([searchable_text(p) for p in pieces])

    @classmethod
    def load(cls, pieces_file: Path = PIECES_FILE, vectors_file: Path = VECTORS_FILE) -> "SearchIndex":
        """Load the saved pieces. Compute their vectors only if the pieces or the model changed."""
        pieces = [Piece(**p) for p in json.loads(pieces_file.read_text(encoding="utf-8"))]
        texts = [searchable_text(p) for p in pieces]
        fingerprint = hashlib.sha256(json.dumps([EMBEDDING_MODEL, texts]).encode()).hexdigest()

        if vectors_file.exists():
            with np.load(vectors_file) as saved:
                if str(saved["fingerprint"]) == fingerprint:
                    return cls(pieces, saved["vectors"])

        vectors = _vectors(texts)
        np.savez(vectors_file, vectors=vectors, fingerprint=fingerprint)
        return cls(pieces, vectors)

    def search(
        self, question: str, by_meaning: int = RESULTS_BY_MEANING, by_keyword: int = RESULTS_BY_KEYWORD
    ) -> list[Result]:
        """Return the pieces closest in meaning, then the best keyword matches that are not among them.

        The meaning search handles other wordings. The keyword search finds codes, names and details that
        are a small part of a long piece.
        """
        scores = self.vectors @ _vectors([f"search_query: {question}"])[0]
        found = [int(i) for i in np.argsort(-scores)[:by_meaning]]
        matches = self.keywords.scores(question)
        ranked = [int(i) for i in np.argsort(-matches, kind="stable")[:by_keyword] if matches[i] > 0]
        found += [i for i in ranked if i not in found]
        return [Result(self.pieces[i], float(scores[i])) for i in found]


def main() -> None:
    """Search for the question given on the command line."""
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        raise SystemExit('Usage: uv run python -m docs_agent.search "your question"')
    try:
        results = SearchIndex.load().search(question)
    except FileNotFoundError:
        raise SystemExit("No pieces yet. Run: uv run python -m docs_agent.reading") from None
    except OpenAIError as error:
        raise SystemExit(f"Ollama did not answer ({error}). Is it running?") from None

    for number, result in enumerate(results, 1):
        preview = " ".join(result.piece.text.split())[:200]
        print(f"{number}. [{result.score:.2f}] {result.piece.file}, {result.piece.location}\n   {preview}\n")


if __name__ == "__main__":
    main()
