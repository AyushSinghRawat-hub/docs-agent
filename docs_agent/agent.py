"""Answer questions about the documents, with sources.

Run: uv run python -m docs_agent.agent "your question"
"""

import re
import sys
from dataclasses import dataclass, field

from openai import OpenAIError
from smolagents import AgentError, Model, Tool, ToolCallingAgent, tool

from docs_agent.config import MAX_SEARCHES, MAX_STEPS
from docs_agent.models import chat_model
from docs_agent.pieces import Piece
from docs_agent.search import SearchIndex

NOT_FOUND = "I can't find this in your documents."

INSTRUCTIONS = f"""You answer questions about the user's documents.

Rules:
- Always call search_documents first. Never answer from your own knowledge.
- Use list_documents only if the user asks which documents there are.
- Every text you get starts with a source number, such as [S12]. Put the number of the text that contains
  the answer after each fact, for example: "The cable is 3 m long [S12]."
- If the texts don't contain the answer, search once more with different words, not with the same query.
- A text about the same topic is not enough. If no text states the answer itself, the final answer must be
  exactly: {NOT_FOUND}
- Keep the final answer short, and copy numbers and names exactly.
"""


@dataclass
class Seen:
    """What the tools have shown to the model while it works on one question."""

    index: SearchIndex
    numbers: set[int] = field(default_factory=set)
    listed_files: bool = False
    searches: int = 0

    def file_names(self) -> str:
        return "\n".join(dict.fromkeys(p.file for p in self.index.pieces))


@dataclass(frozen=True)
class Answer:
    """The answer of the agent and the pieces it cites."""

    text: str
    sources: dict[int, Piece] = field(default_factory=dict)


def cited_numbers(text: str) -> list[int]:
    """Return the source numbers in a text, such as 12 for [S12], without repeats."""
    return list(dict.fromkeys(int(n) for n in re.findall(r"\bS(\d+)\b", text)))


def gave_up(answer: str) -> bool:
    """Tell whether an answer says that nothing was found. The model doesn't always use the exact sentence."""
    answer = answer.replace("\u2019", "'")
    if NOT_FOUND.rstrip(".") in answer:
        return True
    return (
        not cited_numbers(answer)
        and re.search(r"\bI (can't|cannot|couldn't|could not) find\b", answer) is not None
    )


def place(piece: Piece) -> str:
    """Return the file and the location, with only the last two headings."""
    return f"{piece.file}, {' > '.join(piece.location.split(' > ')[-2:])}"


def build_tools(seen: Seen) -> list[Tool]:
    """Return the three tools. They note in `seen` what they show to the model."""
    index = seen.index
    numbers = {piece: number for number, piece in enumerate(index.pieces, 1)}

    def show(pieces: list[Piece]) -> str:
        seen.numbers.update(numbers[p] for p in pieces)
        return "\n\n".join(f"[S{numbers[p]}] {place(p)}\n{p.text}" for p in pieces)

    @tool
    def list_documents() -> str:
        """List the names of the user's documents."""
        seen.listed_files = True
        return seen.file_names()

    @tool
    def search_documents(query: str) -> str:
        """Search all documents by meaning. Returns the closest texts, which may not contain the answer.

        Args:
            query: What to look for, as a full question or phrase.
        """
        if seen.searches >= MAX_SEARCHES:
            return "No more searches. Answer from the texts that you already have."
        seen.searches += 1
        return show([result.piece for result in index.search(query)])

    @tool
    def read_page(source: str) -> str:
        """Read the whole page, slide or section that a text comes from. Use it if a text is cut off.

        Args:
            source: The source number of the text, for example S12.
        """
        found = cited_numbers(source)
        if not found or not 1 <= found[0] <= len(index.pieces):
            return "Unknown source. Use a number from search_documents, for example S12."
        wanted = index.pieces[found[0] - 1]
        return show([p for p in index.pieces if (p.file, p.location) == (wanted.file, wanted.location)])

    return [list_documents, search_documents, read_page]


def words_of(text: str) -> set[str]:
    """Return all words and numbers of a text in lower case."""
    return set(re.findall(r"\w+", text.lower()))


def facts(answer: str) -> list[str]:
    """Return the numbers and the capitalized words of an answer, which are usually names.

    The first word of a sentence is skipped unless it is a number, because its capital letter says nothing.
    """
    text = re.sub(r"\[[^\]]*\]", "", answer)
    starts = {m.start(1) for m in re.finditer(r"(?:^|[.!?:]\s|\n)[\s*#\"-]*(\w)", text)}
    matches = re.finditer(r"\w+", text)
    found = [m[0] for m in matches if m[0][0].isdigit() or (m[0][0].isupper() and m.start() not in starts)]
    return list(dict.fromkeys(found))


def check_answer(answer: str, question: str, seen: Seen) -> bool:
    """Accept an answer only if the texts that it cites support it, or if it says that it found nothing.

    The error message goes back to the model, which can then correct its answer.
    """
    if gave_up(answer):
        if seen.searches < 2:
            raise ValueError("Search once more with other words before you give up.")
        return True
    cited = cited_numbers(answer)
    if unknown := [n for n in cited if n not in seen.numbers]:
        raise ValueError(f"These sources were not in your search results: {unknown}. Cite only those.")
    if cited:
        evidence = "\n".join(f"{place(p)}\n{p.text}" for p in (seen.index.pieces[n - 1] for n in cited))
    elif seen.listed_files and not seen.numbers:
        evidence = seen.file_names()  # a question about the files themselves has no source number
    else:
        raise ValueError(f"The answer has no source number like [S12]. Add it, or answer: {NOT_FOUND}")
    known = words_of(f"{question}\n{evidence}")
    for fact in facts(answer):
        if fact.lower() in known:
            continue
        # Often the fact is right, but the model cites the wrong text.
        better = [n for n in sorted(seen.numbers) if fact.lower() in words_of(seen.index.pieces[n - 1].text)]
        if better:
            places = ", ".join(f"[S{n}]" for n in better)
            raise ValueError(f"'{fact}' is not in the source you cite, but in {places}. Correct the source.")
        raise ValueError(
            f"'{fact}' is in none of the texts. Don't use your own knowledge. Leave it out, or search again."
        )
    return True


def ask(question: str, index: SearchIndex, model: Model | None = None) -> Answer:
    """Answer one question. Each question gets a new agent, so old texts don't fill the model's memory."""
    seen = Seen(index)
    agent = ToolCallingAgent(
        tools=build_tools(seen),
        model=model or chat_model(),
        max_steps=MAX_STEPS,
        final_answer_checks=[lambda answer, memory, agent: check_answer(str(answer), question, seen)],
        verbosity_level=0,
    )
    # The standard prompt of smolagents explains its plain text format, which this project doesn't use.
    agent.prompt_templates["system_prompt"] = INSTRUCTIONS
    text = str(agent.run(question)).strip()
    if gave_up(text):
        return Answer(NOT_FOUND)
    try:
        # When the agent runs out of steps, smolagents returns an answer that was not checked.
        check_answer(text, question, seen)
    except ValueError:
        return Answer(NOT_FOUND)
    return Answer(text, {n: index.pieces[n - 1] for n in cited_numbers(text)})


def main() -> None:
    """Answer the question given on the command line."""
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        raise SystemExit('Usage: uv run python -m docs_agent.agent "your question"')
    try:
        answer = ask(question, SearchIndex.load())
    except FileNotFoundError:
        raise SystemExit("No pieces yet. Run: uv run python -m docs_agent.reading") from None
    except (OpenAIError, AgentError) as error:
        raise SystemExit(f"The model did not answer ({error}). Is Ollama running?") from None

    print(answer.text)
    if answer.sources:
        print("\nSources:")
        for number, piece in answer.sources.items():
            print(f"  [S{number}] {place(piece)}")


if __name__ == "__main__":
    main()
