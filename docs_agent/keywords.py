"""Rank pieces by the words they share with a question (BM25)."""

import math
import re
from collections import Counter

import numpy as np

# The usual BM25 settings: how fast repeated words stop to count, and how much long texts are held back.
K1 = 1.2
B = 0.75


def tokens(text: str) -> list[str]:
    """Return the words of a text in lower case. Codes such as B-200 stay in one piece."""
    return re.findall(r"\w+(?:-\w+)*", text.lower())


class KeywordIndex:
    """Word counts of all texts. A shared word counts more if few texts contain it."""

    def __init__(self, texts: list[str]) -> None:
        self.counts = [Counter(tokens(text)) for text in texts]
        lengths = [sum(count.values()) for count in self.counts]
        average = sum(lengths) / max(len(lengths), 1) or 1
        self.length_factors = [K1 * (1 - B + B * length / average) for length in lengths]
        self.frequency = Counter(word for count in self.counts for word in count)

    def scores(self, question: str) -> np.ndarray:
        """Return one score per text. Zero means that no word is shared."""
        words = [w for w in set(tokens(question)) if w in self.frequency]
        total = len(self.counts)
        rarity = {
            w: math.log(1 + (total - self.frequency[w] + 0.5) / (self.frequency[w] + 0.5)) for w in words
        }
        return np.array(
            [
                sum(rarity[w] * count[w] * (K1 + 1) / (count[w] + factor) for w in words if w in count)
                for count, factor in zip(self.counts, self.length_factors, strict=True)
            ]
        )
