"""Rebuild lines and tables from the single words of a PDF page.

The light PDF mode of Docling uses no AI models, so it doesn't recognize tables. This module finds them by
position: words that stand below each other in at least three columns.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass

MIN_COLUMNS = 3
VALUE = re.compile(r"\W*\d")  # a text that starts with a number, such as "5 V" or "± 2%"


@dataclass(frozen=True)
class Cell:
    """A text and its box on the page. The top is larger than the bottom."""

    left: float
    right: float
    top: float
    bottom: float
    text: str

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2

    @property
    def height(self) -> float:
        return self.top - self.bottom


def _join(cells: list[Cell]) -> Cell:
    return Cell(
        left=min(c.left for c in cells),
        right=max(c.right for c in cells),
        top=max(c.top for c in cells),
        bottom=min(c.bottom for c in cells),
        text=" ".join(c.text for c in cells),
    )


def rows_of(words: Iterable[Cell]) -> list[list[Cell]]:
    """Group words into rows from top to bottom, and join the words of a row that are close together."""
    rows: list[list[Cell]] = []
    for word in sorted(words, key=lambda w: -w.middle):
        # Same row: the middle of this word is inside the first word of the row.
        if rows and rows[-1][0].bottom <= word.middle <= rows[-1][0].top:
            rows[-1].append(word)
        else:
            rows.append([word])
    return [_cells_of(row) for row in rows]


def _cells_of(row: list[Cell]) -> list[Cell]:
    groups: list[list[Cell]] = []
    for word in sorted(row, key=lambda w: w.left):
        # A space between two words is much narrower than the height of the text.
        if groups and word.left - groups[-1][-1].right < 0.8 * max(word.height, groups[-1][-1].height):
            groups[-1].append(word)
        else:
            groups.append([word])
    return [_join(group) for group in groups]


def _overlap(a: Cell, b: Cell) -> bool:
    return a.left < b.right and b.left < a.right


def _same_columns(a: list[Cell], b: list[Cell]) -> bool:
    return len(a) == len(b) >= MIN_COLUMNS and all(_overlap(x, y) for x, y in zip(a, b, strict=True))


def _header_above(rows: list[list[Cell]], first: int) -> tuple[int, list[str]]:
    """Return where the header of a table starts and its text per column.

    A header can have several lines, and each line can leave some columns empty. A line with a cell that is not
    above exactly one column is not part of the header. Small footnote numbers are left out.
    """
    columns = rows[first]
    parts: list[list[str]] = [[] for _ in columns]
    start = first
    while start > 0:
        row, below = rows[start - 1], rows[start]
        row = [cell for cell in row if cell.height > 0.6 * columns[0].height]
        if not row:
            break
        gap = min(c.bottom for c in row) - max(c.top for c in below)
        targets = [[i for i, column in enumerate(columns) if _overlap(cell, column)] for cell in row]
        is_title = max(cell.height for cell in row) > 1.4 * columns[0].height
        if is_title or gap > 1.5 * columns[0].height or any(len(t) != 1 for t in targets):
            break
        for cell, (column,) in zip(row, targets, strict=True):
            parts[column].insert(0, cell.text)
        start -= 1
    return start, [" ".join(p) for p in parts]


def page_lines(words: Iterable[Cell]) -> list[str]:
    """Return the text of a page. Each value of a table gets the header of its column."""
    rows = rows_of(words)
    lines: list[str] = []
    done = 0  # rows before this one are already in `lines`
    first = 0
    while first < len(rows):
        end = first + 1
        while end < len(rows) and _same_columns(rows[first], rows[end]):
            end += 1
        if end - first >= 2:
            start, header = _header_above(rows, first)
            if start < done or not all(header):
                if any(VALUE.match(cell.text) for cell in rows[first]):
                    first = end  # the first row holds values, so the header is unknown
                    continue
                # The first row is the last line of the header. Columns with a longer header start above it.
                header = [
                    f"{above} {cell.text}".strip() for above, cell in zip(header, rows[first], strict=True)
                ]
                start = max(start, done)
                first += 1
            lines += [_plain(row) for row in rows[done:start]]
            for row in rows[first:end]:
                lines.append("; ".join(f"{h} = {cell.text}" for h, cell in zip(header, row, strict=True)))
            done = end
        first = end
    return lines + [_plain(row) for row in rows[done:]]


def _plain(row: list[Cell]) -> str:
    return " | ".join(cell.text for cell in row)
