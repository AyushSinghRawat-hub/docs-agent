"""Ask the questions of a file and score the answers.

Run: DOCS_AGENT_DOCUMENTS=samples uv run python -m docs_agent.evaluate samples/questions.json
"""

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from docs_agent.agent import NOT_FOUND, Answer, ask, place
from docs_agent.config import INDEX_DIR
from docs_agent.search import SearchIndex

RESULTS_FILE = INDEX_DIR / "results.json"


def score(case: dict[str, Any], answer: Answer) -> tuple[bool, bool]:
    """Return whether the answer is right and whether it cites a right place.

    A question without an expected answer is right only if the agent says that it can't find it.
    """
    if case["expected"] is None:
        refused = answer.text == NOT_FOUND
        return refused, refused
    right = re.search(case["expected"], answer.text, re.IGNORECASE | re.DOTALL) is not None
    cited = any(
        piece.file == case["file"] and any(part in piece.location for part in case["locations"])
        for piece in answer.sources.values()
    )
    return right, cited


def main() -> None:
    """Run all questions, print each result and save them."""
    if len(sys.argv) != 2:
        raise SystemExit("Usage: uv run python -m docs_agent.evaluate questions.json")
    cases = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    index = SearchIndex.load()
    results = []
    for number, case in enumerate(cases, 1):
        start = time.perf_counter()
        try:
            answer = ask(case["question"], index)
        except Exception as error:  # noqa: BLE001 - a crash counts as a wrong answer
            answer = Answer(f"{type(error).__name__}: {error}")
        right, cited = score(case, answer)
        results.append(
            {
                "question": case["question"],
                "answerable": case["expected"] is not None,
                "right": right,
                "right_source": cited,
                "answer": answer.text,
                "sources": [place(piece) for piece in answer.sources.values()],
                "seconds": round(time.perf_counter() - start),
            }
        )
        RESULTS_FILE.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
        mark = "RIGHT" if right and cited else "RIGHT, WRONG SOURCE" if right else "WRONG"
        print(
            f"{number}. {mark}: {case['question']}\n   {answer.text}\n   {results[-1]['sources']}", flush=True
        )

    for label, answerable in (("In the documents", True), ("Not in the documents", False)):
        group = [r for r in results if r["answerable"] == answerable]
        right = sum(r["right"] for r in group)
        full = sum(r["right"] and r["right_source"] for r in group)
        print(f"{label}: {right} of {len(group)} right, {full} with the right source")


if __name__ == "__main__":
    main()
