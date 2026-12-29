import argparse

from app.core.config import get_settings
from app.core.dependencies import get_embedder, get_vector_store

parser = argparse.ArgumentParser(
    description="Show raw retrieval results, ignoring the threshold."
)
parser.add_argument("question")
parser.add_argument("--top-k", type=int, default=8)
args = parser.parse_args()

threshold = get_settings().rag_min_score
hits = get_vector_store().search(get_embedder().embed_query(args.question), args.top_k)
print(f"\nThreshold: {threshold}\n")
for rank, h in enumerate(hits, start=1):
    verdict = "PASS " if h.score >= threshold else "below"
    print(f"{rank}. {h.score:.3f} {verdict}  {h.filename} | {h.section}")
    print(f"        {h.text[:90]!r}")
