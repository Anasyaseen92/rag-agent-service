def chunk_words(text: str, size: int = 60, overlap: int = 10) -> list[str]:
    """Split ``text`` into overlapping chunks of at most ``size`` words.

    Each new chunk starts ``size - overlap`` words after the previous one.
    """
    if size <= 0:
        raise ValueError("size must be greater than 0")
    if overlap < 0:
        raise ValueError("overlap must not be negative")
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")

    words = text.split()
    step = size - overlap
    chunks: list[str] = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks
