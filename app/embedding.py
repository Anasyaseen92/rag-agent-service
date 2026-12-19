import hashlib
import math
import re

# Common English words that carry little meaning for retrieval.
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
        "from", "how", "i", "in", "is", "it", "my", "of", "on", "or", "the",
        "to", "what", "when", "with", "you", "your",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase, split into [a-z0-9]+ tokens, and drop stopwords."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class HashingEmbedder:
    """Turns text into a fixed-size, unit-length vector using the hashing trick."""

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("dim must be greater than 0")
        self.dim = dim

    def _bucket(self, token: str) -> int:
        # md5 is stable across runs; Python's hash() is randomized per process.
        return int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % self.dim

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in tokenize(text):
            vector[self._bucket(token)] += 1.0
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0.0:
            return vector  # all tokens were stopwords (or text was empty)
        return [v / norm for v in vector]
