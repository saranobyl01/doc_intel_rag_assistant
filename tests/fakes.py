import math
import re
import zlib

DIMS = 256


class FakeEmbedder:
    """Deterministic stand-in for Ollama: hashes each word into one of DIMS slots."""

    model = "fake"

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * DIMS
        for word in re.findall(r"\w+", text.lower()):
            vec[zlib.crc32(word.encode()) % DIMS] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM:
    def __init__(self, pieces=("Two years ", "[1].")):
        self.pieces = list(pieces)
        self.calls = []

    def stream(self, messages):
        self.calls.append(messages)
        yield from self.pieces
