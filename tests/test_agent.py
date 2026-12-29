import numpy as np
import pytest
from smolagents import ChatMessage, MessageRole, Model
from smolagents.models import ChatMessageToolCall, ChatMessageToolCallFunction

from docs_agent.agent import NOT_FOUND, Seen, ask, build_tools, cited_numbers, facts, gave_up
from docs_agent.models import native_messages
from docs_agent.pieces import Piece
from docs_agent.search import Result, SearchIndex

PIECES = [
    Piece("power.pdf", "page 4", "Weight: 0.10 kg"),
    Piece("power.pdf", "page 4", "Warranty: 2 year"),
    Piece("cars.docx", "Report > Results > Age", "Most people were young."),
]


class FakeIndex(SearchIndex):
    """A search that always finds the second piece. No Ollama needed."""

    def __init__(self) -> None:
        super().__init__(PIECES, np.empty((0, 0)))

    def search(self, question: str, limit: int = 5) -> list[Result]:
        return [Result(PIECES[1], 0.9)]


class ScriptedModel(Model):
    """A model that gives prepared replies: (tool name, arguments)."""

    def __init__(self, *replies: tuple[str, dict]) -> None:
        super().__init__(model_id="scripted")
        self.replies = list(replies)
        self.seen: list[list[ChatMessage]] = []

    def generate(self, messages, **kwargs) -> ChatMessage:
        self.seen.append(messages)
        name, arguments = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        call = ChatMessageToolCall(
            id="call_1", type="function", function=ChatMessageToolCallFunction(name=name, arguments=arguments)
        )
        text = str(arguments.get("answer", ""))
        return ChatMessage(role=MessageRole.ASSISTANT, content=text, tool_calls=[call])


SEARCH = ("search_documents", {"query": "warranty"})


def final(text: str) -> tuple[str, dict]:
    return "final_answer", {"answer": text}


def test_answer_names_the_file_and_page():
    answer = ask("How long is the warranty?", FakeIndex(), ScriptedModel(SEARCH, final("2 years [S2].")))
    assert answer.text == "2 years [S2]."
    assert answer.sources == {2: PIECES[1]}


@pytest.mark.parametrize(
    "bad", ["2 years.", "2 years [S3].", "2 years [S99].", "The Tesla has 2 years [S2].", "3 years [S2]."]
)
def test_missing_or_invented_source_is_sent_back_to_the_model(bad: str):
    model = ScriptedModel(SEARCH, final(bad), final("2 years [S2]."))
    assert ask("How long is the warranty?", FakeIndex(), model).text == "2 years [S2]."
    assert "Error" in str(model.seen[2][-1].content)


def test_answer_without_source_is_never_shown():
    assert (
        ask("How long is the warranty?", FakeIndex(), ScriptedModel(SEARCH, final("2 years."))).text
        == NOT_FOUND
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (NOT_FOUND, True),
        ("The answer is: I can't find this in your documents [S99].", True),
        ("I can\u2019t find this in your documents.", True),
        ("I cannot find the price in your documents.", True),
        ("The weight is 2 kg [S2]. I can't find the price.", False),
        ("2 years [S2].", False),
    ],
)
def test_gave_up(text: str, expected: bool):
    assert gave_up(text) is expected


def test_not_found_has_no_sources():
    answer = ask("Who won?", FakeIndex(), ScriptedModel(SEARCH, final(f"{NOT_FOUND} [S2]")))
    assert (answer.text, answer.sources) == (NOT_FOUND, {})


def test_read_page_returns_the_whole_page_and_marks_it_as_seen():
    seen = Seen(FakeIndex())
    _, _, read_page = build_tools(seen)
    assert "Weight" in read_page("S2")
    assert "Warranty" in read_page("[S2]")
    assert seen.numbers == {1, 2}
    assert "Unknown source" in read_page("S99")
    assert "Unknown source" in read_page("page 4")


def test_the_number_of_searches_is_limited():
    _, search_documents, _ = build_tools(Seen(FakeIndex()))
    results = [search_documents("warranty") for _ in range(4)]
    assert all("Warranty" in r for r in results[:3])
    assert results[3].startswith("No more searches")


def test_list_documents_has_no_repeats():
    list_documents, *_ = build_tools(Seen(FakeIndex()))
    assert list_documents() == "power.pdf\ncars.docx"


def test_cited_numbers():
    assert cited_numbers("A [S12]. B [S3, S12]. The VS22 has 5 V.") == [12, 3]


def test_question_about_the_files_needs_no_source_number():
    model = ScriptedModel(("list_documents", {}), final("You have power.pdf and cars.docx."))
    assert ask("Which documents do I have?", FakeIndex(), model).text == "You have power.pdf and cars.docx."


def test_facts_are_names_and_numbers():
    assert facts("The most popular brand is **Tata** with 42% [S7]. Therefore, Hyundai is second.") == [
        "Tata",
        "42",
        "Hyundai",
    ]
    assert facts("12 people") == ["12"]


def test_wrong_source_is_corrected_with_a_hint():
    model = ScriptedModel(
        SEARCH, ("read_page", {"source": "S2"}), final("The weight is 0.10 [S2]."), final("0.10 [S1]")
    )
    assert ask("How heavy is it?", FakeIndex(), model).text == "0.10 [S1]"
    assert "but in [S1]" in str(model.seen[3][-1].content)


def test_not_found_needs_a_second_search():
    model = ScriptedModel(SEARCH, final(NOT_FOUND), SEARCH, final("2 years [S2]."))
    assert ask("How long is the warranty?", FakeIndex(), model).text == "2 years [S2]."
    assert "Search once more" in str(model.seen[2][-1].content)


def test_plain_messages_are_accepted():
    assert native_messages([{"role": "user", "content": "Hello"}]) == [{"role": "user", "content": "Hello"}]


def test_tool_history_is_sent_in_the_native_format():
    def message(role: MessageRole, text: str) -> ChatMessage:
        return ChatMessage(role=role, content=[{"type": "text", "text": text}])

    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "search_documents", "arguments": {"query": "a"}},
    }
    native = native_messages(
        [
            message(MessageRole.SYSTEM, "Rules"),
            message(MessageRole.USER, "New task:\nHow long?"),
            message(MessageRole.ASSISTANT, ""),
            message(MessageRole.TOOL_CALL, f"Calling tools:\n{[call]}"),
            message(MessageRole.TOOL_RESPONSE, "Observation:\n[S2] 2 year"),
            message(MessageRole.TOOL_RESPONSE, "Error:\nTry again"),
        ]
    )
    assert [m["role"] for m in native] == ["system", "user", "assistant", "tool", "user"]
    assert native[2]["tool_calls"][0]["function"]["arguments"] == '{"query": "a"}'
    assert native[3] == {"role": "tool", "tool_call_id": "c1", "content": "[S2] 2 year"}
