"""Acceptance tests for the minimal RAG pipeline (Module 3.5).

Seven parts: chunking, embedding, vector store, ingestion, FakeLLM,
prompt building, and answering. 20 tests in total, counting parametrized cases.
"""

import ast
import inspect
from pathlib import Path

import pytest

from app import embedding
from app.chunking import chunk_words
from app.embedding import HashingEmbedder
from app.ingest import load_chunks
from app.llm import FakeLLM
from app.rag import Answer, answer, build_prompt
from app.store import Chunk, InMemoryVectorStore

DOCS = Path(__file__).resolve().parent.parent / "data" / "docs"
IDK = "I don't know based on the documents."


class SpyLLM:
    """Records every prompt and returns a fixed reply (or FakeLLM's reply)."""

    def __init__(self, reply: str | None = None) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply if self.reply is not None else FakeLLM().complete(prompt)


@pytest.fixture
def store() -> InMemoryVectorStore:
    s = InMemoryVectorStore()
    s.add(load_chunks(str(DOCS)))
    return s


# Part 1: chunking ---------------------------------------------------------


def test_chunks_respect_size_and_overlap():
    words = [f"w{i}" for i in range(130)]
    chunks = chunk_words(" ".join(words), size=60, overlap=10)
    assert [len(c.split()) for c in chunks] == [60, 60, 30]
    assert chunks[1].split()[0] == "w50"  # next chunk starts at size - overlap
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]


def test_empty_text_gives_no_chunks():
    assert chunk_words("") == []
    assert chunk_words("   \n\t ") == []


@pytest.mark.parametrize("size, overlap", [(0, 0), (10, -1), (10, 10)])
def test_invalid_chunk_settings_raise(size, overlap):
    with pytest.raises(ValueError):
        chunk_words("some words here", size=size, overlap=overlap)


# Part 2: embedding --------------------------------------------------------


def test_embeddings_are_deterministic_and_normalized():
    e = HashingEmbedder()
    v1 = e.embed("Refunds go to the original payment method")
    v2 = HashingEmbedder().embed("Refunds go to the original payment method")
    assert len(v1) == 256
    assert v1 == v2
    assert sum(x * x for x in v1) == pytest.approx(1.0)


def test_stopwords_do_not_change_the_embedding():
    e = HashingEmbedder()
    assert e.embed("the refund is for the item") == e.embed("refund item")


def test_only_stopwords_gives_zero_vector():
    stop = " ".join(sorted(embedding.STOPWORDS)[:3])
    assert HashingEmbedder().embed(stop) == [0.0] * 256


def test_builtin_hash_is_not_used():
    tree = ast.parse(inspect.getsource(embedding))
    calls = [
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert "hash" not in calls


# Part 3: vector store -----------------------------------------------------


def test_search_ranks_by_cosine_similarity():
    s = InMemoryVectorStore()
    s.add(
        [
            Chunk("a#0", "a", "password reset link"),
            Chunk("b#0", "b", "refund payment method"),
        ]
    )
    results = s.search("refund to my payment method", k=2)
    assert [c.id for c, _ in results] == ["b#0", "a#0"]
    assert results[0][1] > results[1][1]


def test_equal_scores_are_ordered_by_chunk_id():
    s = InMemoryVectorStore()
    s.add([Chunk("z#0", "z", "express shipping"), Chunk("m#0", "m", "express shipping")])
    results = s.search("express shipping", k=2)
    assert [c.id for c, _ in results] == ["m#0", "z#0"]
    assert results[0][1] == results[1][1]


def test_search_returns_at_most_k_results(store):
    assert len(store.search("shipping refund password", k=2)) == 2


def test_empty_store_returns_nothing():
    assert InMemoryVectorStore().search("anything") == []


# Part 4: ingestion --------------------------------------------------------


def test_load_chunks_sorts_files_and_numbers_chunks(tmp_path):
    (tmp_path / "zeta.md").write_text(" ".join(f"z{i}" for i in range(15)), encoding="utf-8")
    (tmp_path / "alpha.md").write_text("one two three", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    chunks = load_chunks(str(tmp_path), size=10, overlap=2)
    assert [c.id for c in chunks] == ["alpha#0", "zeta#0", "zeta#1"]
    assert [c.doc_id for c in chunks] == ["alpha", "zeta", "zeta"]
    assert chunks[2].text.split()[0] == "z8"
    assert {c.doc_id for c in load_chunks(str(DOCS))} == {"accounts", "returns", "shipping"}


# Part 5: FakeLLM ----------------------------------------------------------


def test_fake_llm_returns_first_sentence_with_citation():
    prompt = "Context:\n[returns#1] Refunds are fast. They take 5 days.\n[shipping#0] Other."
    assert FakeLLM().complete(prompt) == "Refunds are fast. [returns#1]"


def test_fake_llm_without_context_says_it_does_not_know():
    assert FakeLLM().complete("Question: anything?") == IDK


# Part 6: prompt -----------------------------------------------------------


def test_prompt_contains_question_and_only_given_chunks():
    chunks = [Chunk("returns#0", "returns", "Return within 30 days.")]
    prompt = build_prompt("How long can I return?", chunks)
    assert "How long can I return?" in prompt
    assert "[returns#0] Return within 30 days." in prompt
    assert "shipping#" not in prompt and "accounts#" not in prompt


# Part 7: answering --------------------------------------------------------


def test_answer_is_grounded_and_cited(store):
    result = answer("How many days do I have to return items?", store, FakeLLM())
    assert isinstance(result, Answer)
    assert "30 days" in result.text
    assert result.citations and all(c.startswith("returns#") for c in result.citations)


def test_citations_are_limited_to_retrieved_chunks_and_deduplicated(store):
    retrieved = [c.id for c, _ in store.search("refund payment method", k=3)]
    first = retrieved[0]
    spy = SpyLLM(reply=f"Answer [{first}] again [{first}] and [made-up#9].")
    result = answer("refund payment method", store, spy)
    assert result.citations == [first]


def test_irrelevant_question_does_not_call_the_model(store):
    spy = SpyLLM()
    # Chosen so no token hash-collides with the docs strongly enough to reach min_score.
    result = answer("Best pizza recipe?", store, spy)
    assert result == Answer(IDK, [])
    assert spy.prompts == []
