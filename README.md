# rag-agent-service

A minimal, dependency-free **Retrieval-Augmented Generation (RAG)** pipeline in Python, built step by step as part of an AI engineering course.

It answers questions from a small set of policy documents, cites its sources, and says *"I don't know based on the documents."* when nothing relevant is found, without calling the model.

## How it works

```
load docs → chunk → embed → store → search → filter (min_score) → prompt → LLM → validate citations
```

| Module | Purpose |
|---|---|
| `app/chunking.py` | `chunk_words()`: splits text into overlapping word chunks |
| `app/embedding.py` | `HashingEmbedder`: deterministic, normalized vectors (md5 hashing trick) |
| `app/store.py` | `Chunk` and `InMemoryVectorStore`: cosine-similarity search with stable tie-breaking |
| `app/ingest.py` | `load_chunks()`: reads `data/docs/*.md` into chunks with IDs like `returns#0` |
| `app/llm.py` | `LLM` protocol and `FakeLLM`: an offline, deterministic stand-in model |
| `app/rag.py` | `build_prompt()` and `answer()`: retrieval, relevance gate, generation, citation filtering |
| `app/hello.py` | `greet()`: warm-up example from chapter 1 |

The sample documents are in `data/docs/`: `shipping.md`, `returns.md` and `accounts.md`.

## Setup

Requires Python 3.11+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the tests

```powershell
pytest -q                     # all tests (23)
pytest tests/test_rag.py -v   # RAG acceptance tests (20)
```

## Try it

```python
from app.ingest import load_chunks
from app.store import InMemoryVectorStore
from app.llm import FakeLLM
from app.rag import answer

store = InMemoryVectorStore()
store.add(load_chunks("data/docs"))

print(answer("How many days do I have to return items?", store, FakeLLM()))
# -> cites returns#0

print(answer("Best pizza recipe?", store, FakeLLM()))
# -> Answer(text="I don't know based on the documents.", citations=[])
```

## Key design choices

- **Relevance gate:** chunks scoring below `min_score` (default 0.1) are dropped. If none remain, the LLM is never called.
- **Trusted citations:** only IDs of chunks that were actually retrieved are kept, with duplicates removed.
- **Deterministic:** uses `hashlib.md5`, not Python's randomized `hash()`, so results are the same on every run.
- **Swappable model:** any object with `complete(prompt) -> str` can replace `FakeLLM`.

## Limitations

- Hashing into 256 dimensions causes word collisions, so unrelated words can look similar.
- There is no stemming: `item` and `items` count as different words.
- `FakeLLM` echoes the first sentence of the top chunk; it does not reason.

## Project structure

```
rag-agent-service/
├── app/            # pipeline modules
├── data/docs/      # policy documents
├── tests/          # pytest tests
├── pyproject.toml  # project + pytest config
└── requirements.txt
```
