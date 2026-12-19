import re
from dataclasses import dataclass, field

from app.llm import IDK, LLM
from app.store import Chunk, InMemoryVectorStore

_CITATION = re.compile(r"\[([^\]]+)\]")


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    context = "\n".join(f"[{chunk.id}] {chunk.text}" for chunk in chunks)
    return (
        "Answer the question using only the context below. "
        "Cite the chunk ids you used in square brackets. "
        f'If the context does not contain the answer, say "{IDK}"\n\n'
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def answer(
    question: str,
    store: InMemoryVectorStore,
    llm: LLM,
    k: int = 3,
    min_score: float = 0.1,
) -> Answer:
    results = store.search(question, k=k)
    relevant = [chunk for chunk, score in results if score >= min_score]
    if not relevant:
        return Answer(IDK, [])  # no evidence: never call the model

    text = llm.complete(build_prompt(question, relevant))

    allowed = {chunk.id for chunk in relevant}
    citations: list[str] = []
    for cid in _CITATION.findall(text):
        if cid in allowed and cid not in citations:
            citations.append(cid)
    return Answer(text, citations)
