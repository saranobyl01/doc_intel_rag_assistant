from app.core.dependencies import get_embedder, get_vector_store

ON_TOPIC = [
    "How long is the warranty?",
    "Why was the launch delayed?",
    "What is the meal allowance when travelling?",
    "How many days can I work remotely?",
    "Who will update the customer FAQ?",
    "Who will finish the API tests?",
]
OFF_TOPIC = [
    "What is the capital of France?",
    "Recipe for chocolate cake",
    "What is the boiling point of water?",
]

embedder, vectors = get_embedder(), get_vector_store()


def best_score(question: str) -> float:
    hits = vectors.search(embedder.embed_query(question), top_k=1)
    return hits[0].score if hits else 0.0


on = [(q, best_score(q)) for q in ON_TOPIC]
off = [(q, best_score(q)) for q in OFF_TOPIC]
print("ON-TOPIC questions (should be high):")
for q, s in on:
    print(f"  {s:.3f}  {q}")
print("OFF-TOPIC questions (should be low):")
for q, s in off:
    print(f"  {s:.3f}  {q}")
low_on, high_off = min(s for _, s in on), max(s for _, s in off)
print(f"\nLowest on-topic: {low_on:.3f}   Highest off-topic: {high_off:.3f}")
if low_on > high_off:
    print(f"Suggested RAG_MIN_SCORE: about {(low_on + high_off) / 2:.2f}")
else:
    print(
        "The ranges overlap, so no clean threshold exists. Keep it low and rely on the prompt rule."
    )
