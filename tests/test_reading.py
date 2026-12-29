from pathlib import Path

import docx
import pytest
from pptx import Presentation

from docs_agent.reading import find_documents, read_document, split_text


@pytest.mark.parametrize("text", ["word " * 500, "line\n" * 500, "short"])
def test_split_text_respects_the_limit_and_loses_no_words(text: str):
    parts = split_text(text, max_chars=100)
    assert all(len(part) <= 100 for part in parts)
    assert " ".join(parts).split() == text.split()


def test_split_text_ignores_blank_text():
    assert split_text(" \n \n") == []


def test_split_text_removes_control_characters():
    assert split_text("10/\x0720 ms") == ["10/20 ms"]


def test_slides_become_pieces_with_their_number(tmp_path: Path):
    slides = Presentation()
    for title in ("First", "Second"):
        slides.slides.add_slide(slides.slide_layouts[5]).shapes.title.text = title
    path = tmp_path / "talk.pptx"
    slides.save(path)

    pieces = read_document(path)

    assert [(p.file, p.location) for p in pieces] == [("talk.pptx", "slide 1"), ("talk.pptx", "slide 2")]
    assert "Second" in pieces[1].text
    assert "First" not in pieces[1].text


def test_word_pieces_carry_their_headings_and_tables(tmp_path: Path):
    document = docx.Document()
    document.add_heading("Results", 1)
    document.add_heading("Age", 2)
    document.add_paragraph("Most people were young.")
    table = document.add_table(2, 2)
    for cell, text in zip(table._cells, ["Group", "Count", "18-24", "37"], strict=True):
        cell.text = text
    path = tmp_path / "report.docx"
    document.save(path)

    pieces = read_document(path)

    assert [p.location for p in pieces] == ["Results > Age"]
    assert "Most people were young." in pieces[0].text
    assert "18-24" in pieces[0].text
    assert "37" in pieces[0].text


def test_find_documents_skips_other_files(tmp_path: Path):
    for name in ("a.pdf", "B.PPTX", "~$a.docx", ".DS_Store", "notes.txt"):
        (tmp_path / name).touch()
    assert [p.name for p in find_documents(tmp_path)] == ["B.PPTX", "a.pdf"]
