"""Read documents with Docling and split them into pieces that can be searched.

Run: uv run python -m docs_agent.reading
"""

import json
import re
import textwrap
from collections.abc import Iterator
from dataclasses import asdict
from itertools import groupby
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import NativePdfPipelineOptions, TextCellUnit
from docling.document_converter import DocumentConverter, NativePdfFormatOption
from docling_core.transforms.chunker.hierarchical_chunker import HierarchicalChunker
from docling_core.types.doc import DoclingDocument

from docs_agent.config import DOCUMENTS_DIR, MAX_PIECE_CHARS, PIECES_FILE
from docs_agent.layout import Cell, page_lines
from docs_agent.pieces import Piece

SUPPORTED = {".pdf", ".pptx", ".docx"}


def split_text(text: str, max_chars: int = MAX_PIECE_CHARS) -> list[str]:
    """Split a text into parts of at most `max_chars`, at the end of a line where possible."""
    text = re.sub(r"[\x00-\x08\x0e-\x1f]", "", text)  # some PDFs contain invisible control characters
    parts: list[str] = []
    current = ""
    for line in text.splitlines():
        for part in [line] if len(line) <= max_chars else textwrap.wrap(line, max_chars):
            if current and len(current) + 1 + len(part) > max_chars:
                parts.append(current)
                current = part
            else:
                current = f"{current}\n{part}" if current else part
    if current.strip():
        parts.append(current)
    return parts


def _pdf_sections(document: DoclingDocument) -> Iterator[tuple[str, str]]:
    """Yield the location and the text of each PDF page."""
    for page_no in sorted(document.pages):
        words = [
            Cell(p.bbox.l, p.bbox.r, p.bbox.t, p.bbox.b, item.text.strip())
            for item in document.texts
            for p in item.prov
            if p.page_no == page_no and item.text.strip()
        ]
        yield f"page {page_no}", "\n".join(page_lines(words))


def _slide_sections(document: DoclingDocument) -> Iterator[tuple[str, str]]:
    """Yield the location and the text of each slide."""
    for page_no in sorted(document.pages):
        yield f"slide {page_no}", document.export_to_markdown(page_no=page_no, image_placeholder="")


def _word_sections(document: DoclingDocument) -> Iterator[tuple[str, str]]:
    """Yield the headings and the text below them. A Word file has no fixed pages."""
    chunks = HierarchicalChunker().chunk(document)
    for headings, group in groupby(chunks, key=lambda chunk: tuple(chunk.meta.headings or ())):
        yield " > ".join(headings) or "start of the document", "\n".join(chunk.text for chunk in group)


_SECTIONS = {".pdf": _pdf_sections, ".pptx": _slide_sections, ".docx": _word_sections}


def read_document(path: Path) -> list[Piece]:
    """Read one document and return its pieces in reading order."""
    pdf_options = NativePdfPipelineOptions(text_cell_unit=TextCellUnit.WORD)
    converter = DocumentConverter(
        allowed_formats=[InputFormat.PDF, InputFormat.PPTX, InputFormat.DOCX],
        # The light PDF mode uses the text stored in the file and needs no AI models.
        # It can't read scanned pages.
        format_options={InputFormat.PDF: NativePdfFormatOption(pipeline_options=pdf_options)},
    )
    document = converter.convert(path).document
    sections = _SECTIONS[path.suffix.lower()](document)
    return [
        Piece(file=path.name, location=location, text=part)
        for location, text in sections
        for part in split_text(text)
    ]


def find_documents(folder: Path) -> list[Path]:
    """Return the supported files of a folder. Names that start with ~$ are lock files of Office."""
    return sorted(
        p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED and not p.name.startswith("~$")
    )


def main() -> None:
    """Read all documents and save their pieces."""
    paths = find_documents(DOCUMENTS_DIR)
    if not paths:
        raise SystemExit(f"No PDF, PowerPoint or Word files in {DOCUMENTS_DIR}/.")

    pieces: list[Piece] = []
    for path in paths:
        found = read_document(path)
        note = "" if found else "  <- no text found, is it a scan?"
        print(f"{path.name}: {len(found)} pieces, {sum(len(p.text) for p in found)} characters{note}")
        pieces += found

    PIECES_FILE.parent.mkdir(parents=True, exist_ok=True)
    PIECES_FILE.write_text(
        json.dumps([asdict(p) for p in pieces], ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"Saved {len(pieces)} pieces to {PIECES_FILE}")


if __name__ == "__main__":
    main()
