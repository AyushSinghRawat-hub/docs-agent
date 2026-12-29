"""The data that the reading step hands to the search step."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Piece:
    """A part of a document, with the place where it was found."""

    file: str
    location: str
    text: str
