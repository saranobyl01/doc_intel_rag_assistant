import math

from app.core.config import get_settings
from app.core.dependencies import get_embedder


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


QUERY = "How long is the product guarantee?"
SENTENCES = [
    "The lamp comes with a 2-year limited warranty.",  # same meaning, different words
    "Hold the power button for 10 seconds to reset.",  # same product, different topic
    "Bananas are rich in potassium.",  # unrelated
    "How long is the product guarantee?",  # identical text
    "There is no guarantee that the product might work",
    "The lamp has red, green and blue color options",
]

embedder = get_embedder()
print(f"Model: {get_settings().embedding_model}")
q = embedder.embed_query(QUERY)
print(
    f"A vector has {len(q)} numbers. The first five: {[round(x, 3) for x in q[:5]]}\n"
)
print(f"Query: {QUERY}\n")
for text, vec in zip(SENTENCES, embedder.embed_documents(SENTENCES)):
    print(f"  {cosine(q, vec):.3f}  {text}")
