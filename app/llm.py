import re
from typing import Protocol

IDK = "I don't know based on the documents."

_CONTEXT_LINE = re.compile(r"^\[([^\]]+)\]\s*(.+)$")


class LLM(Protocol):
    def complete(self, prompt: str) -> str: ...


class FakeLLM:
    """Deterministic stand-in for a real model: echoes the first cited sentence."""

    def complete(self, prompt: str) -> str:
        for line in prompt.splitlines():
            match = _CONTEXT_LINE.match(line.strip())
            if match:
                chunk_id, text = match.group(1), match.group(2).strip()
                first_sentence = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0]
                return f"{first_sentence} [{chunk_id}]"
        return IDK
