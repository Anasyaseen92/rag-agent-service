from dataclasses import dataclass

from app.embedding import HashingEmbedder


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    text: str


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class InMemoryVectorStore:
    def __init__(self, embedder: HashingEmbedder | None = None) -> None:
        self.embedder = embedder or HashingEmbedder()
        self._items: list[tuple[Chunk, list[float]]] = []

    def add(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            self._items.append((chunk, self.embedder.embed(chunk.text)))

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        if not self._items or k <= 0:
            return []
        query_vector = self.embedder.embed(query)
        scored = [(chunk, cosine(query_vector, vec)) for chunk, vec in self._items]
        # Highest score first; equal scores ordered by chunk id ascending.
        scored.sort(key=lambda pair: (-pair[1], pair[0].id))
        return scored[:k]
