from pathlib import Path

from app.chunking import chunk_words
from app.store import Chunk


def load_chunks(folder: str, size: int = 60, overlap: int = 10) -> list[Chunk]:
    """Read every .md file in ``folder`` (sorted by name) and chunk it."""
    chunks: list[Chunk] = []
    for path in sorted(Path(folder).glob("*.md"), key=lambda p: p.name):
        doc_id = path.stem
        text = path.read_text(encoding="utf-8")
        for i, piece in enumerate(chunk_words(text, size=size, overlap=overlap)):
            chunks.append(Chunk(id=f"{doc_id}#{i}", doc_id=doc_id, text=piece))
    return chunks
