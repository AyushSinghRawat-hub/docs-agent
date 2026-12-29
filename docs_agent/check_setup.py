"""Check that every part of the project works. Run: uv run python -m docs_agent.check_setup"""

import time
from io import BytesIO

from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.document_converter import DocumentConverter
from pptx import Presentation
from smolagents import ToolCallingAgent, tool

from docs_agent.models import chat_model, embed


def check_docling() -> str:
    """Convert a slide that is created in memory."""
    slides = Presentation()
    slide = slides.slides.add_slide(slides.slide_layouts[5])
    slide.shapes.title.text = "Hello from a slide"
    stream = BytesIO()
    slides.save(stream)
    stream.seek(0)
    converter = DocumentConverter(allowed_formats=[InputFormat.PPTX])
    text = converter.convert(DocumentStream(name="hello.pptx", stream=stream)).document.export_to_markdown()
    assert "Hello from a slide" in text, text
    return text.strip()


def check_embeddings() -> str:
    """Check that a related text scores higher than an unrelated one."""
    question, related, unrelated = embed(
        ["How do cats sleep?", "Kittens nap all day.", "The stock market fell."]
    )

    def dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))

    assert dot(question, related) > dot(question, unrelated)
    return f"related {dot(question, related):.2f}, unrelated {dot(question, unrelated):.2f}"


def check_chat() -> str:
    """Ask the chat model for a short reply."""
    reply = chat_model().generate([{"role": "user", "content": "Say hello in one short sentence."}]).content
    assert reply, "empty reply"
    return reply


def check_agent() -> str:
    """Check that the agent calls a tool: the number is only available there."""
    calls = []

    @tool
    def get_page_count(file_name: str) -> int:
        """Return the number of pages of a document.

        Args:
            file_name: Name of the document.
        """
        calls.append(file_name)
        return 47

    agent = ToolCallingAgent(tools=[get_page_count], model=chat_model(), max_steps=4, verbosity_level=0)
    agent.prompt_templates["system_prompt"] = "Answer the question with the help of the tool."
    answer = str(agent.run("How many pages does report.pdf have?"))
    assert calls, f"the agent did not use the tool, it answered: {answer}"
    assert "47" in answer, answer
    return f"tool called with {calls}, answer: {answer}"


def main() -> None:
    """Run all checks and print one line for each."""
    failed = False
    for check in (check_docling, check_embeddings, check_chat, check_agent):
        start = time.perf_counter()
        try:
            result = "OK   " + check()
        except Exception as error:  # noqa: BLE001 - report any failure and go on with the next check
            failed = True
            result = f"FAIL {type(error).__name__}: {error}"
        print(f"{check.__name__:17} {time.perf_counter() - start:5.1f}s  {result}")
    raise SystemExit(failed)


if __name__ == "__main__":
    main()
