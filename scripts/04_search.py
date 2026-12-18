# scripts/04_search.py
import os
from datetime import datetime
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from corpus import encoder

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = encoder(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")  # для отримання повного abstract

SNIPPET_LEN = 200


def encode_query(text: str) -> np.ndarray:
    """Encode a query into a unit-length vector, the same way the corpus was encoded."""
    return np.asarray(model.encode(text, normalize_embeddings=True), dtype=np.float32)


def row_index(vector_id: str) -> int:
    """Map a Pinecone id of the form "paper_<n>" back to the parquet row number."""
    return int(vector_id.split("_")[1])


def print_paper(rank: int, row_idx: int, score_label: str) -> None:
    """Print one result line using the full record from the parquet file."""
    row = df.iloc[row_idx]
    print(f"{rank}. [{score_label}] {row['title']}")
    print(f"   {row['category']}, {row['year']}")
    print(f"   {row['abstract'][:SNIPPET_LEN]}...")


def pinecone_search(query: str, metadata_filter: dict | None = None) -> list[int]:
    """Run a query against Pinecone, print the top-K results and return their row numbers."""
    result = index.query(
        vector=encode_query(query).tolist(),
        top_k=TOP_K,
        include_metadata=True,
        filter=metadata_filter,
    )
    if not result.matches:
        print("   (немає результатів)")
    for rank, match in enumerate(result.matches, start=1):
        if match.metadata["arxiv_id"] != df.iloc[row_index(match.id)]["id"]:
            raise ValueError("Індекс та parquet містять різні статті. Повторіть крок 03.")
        print_paper(rank, row_index(match.id), f"score={match.score:.4f}")
    return [row_index(match.id) for match in result.matches]


# ======================================================
# 1. Pure semantic search
# ======================================================
SEMANTIC_QUERY = "teaching machines to recognize objects in pictures"

print("=" * 70)
print(f"1. Семантичний пошук: \"{SEMANTIC_QUERY}\"")
print("=" * 70)
pinecone_top = pinecone_search(SEMANTIC_QUERY)


# ======================================================
# 2. Search with metadata filters
# ======================================================
FILTER_QUERY = "reinforcement learning"
RECENT_FROM = datetime.now().year - 4

print("\n" + "=" * 70)
print(f"2A. \"{FILTER_QUERY}\": year >= {RECENT_FROM}, category = cs.LG")
print("=" * 70)
top_recent = pinecone_search(
    FILTER_QUERY,
    {"year": {"$gte": RECENT_FROM, "$lte": RECENT_FROM + 4}, "category": {"$eq": "cs.LG"}},
)

print("\n" + "=" * 70)
print(f"2B. \"{FILTER_QUERY}\": year < 2015, будь-яка категорія")
print("=" * 70)
top_old = pinecone_search(FILTER_QUERY, {"year": {"$lt": 2015}})

print("\nПорівняння видачі A і B:")
for label, rows in (("A", top_recent), ("B", top_old)):
    subset = df.iloc[rows]
    if subset.empty:
        print(f"   {label}: порожньо")
        continue
    print(f"   {label}: роки {subset['year'].min()}–{subset['year'].max()}, "
          f"категорії {sorted(subset['category'].unique())}")
print(f"   Спільних статей у топ-{TOP_K}: {len(set(top_recent) & set(top_old))}")


# ======================================================
# 3. Similarity metrics on local embeddings
# ======================================================
embeddings = np.load("embeddings/embeddings.npy")
query_vec = encode_query(SEMANTIC_QUERY)

dot = embeddings @ query_vec
cosine = dot / (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_vec))
l2 = np.linalg.norm(embeddings - query_vec, axis=1)

# Higher is better for cosine and dot product, lower is better for L2 distance
top_cosine = np.argsort(-cosine)[:TOP_K].tolist()
top_dot = np.argsort(-dot)[:TOP_K].tolist()
top_l2 = np.argsort(l2)[:TOP_K].tolist()

print("\n" + "=" * 70)
print(f"3. Порівняння метрик на локальних ембеддингах: \"{SEMANTIC_QUERY}\"")
print("=" * 70)
for name, top, scores in (
    ("Cosine similarity", top_cosine, cosine),
    ("Dot product", top_dot, dot),
    ("L2-distance", top_l2, l2),
):
    print(f"\n--- {name} ---")
    for rank, row_idx in enumerate(top, start=1):
        print_paper(rank, row_idx, f"{scores[row_idx]:.4f}")

print("\nПідсумок:")
print(f"   топ-{TOP_K} cosine == dot product: {top_cosine == top_dot}")
print(f"   топ-{TOP_K} cosine == L2:          {top_cosine == top_l2}")
print(f"   топ-{TOP_K} cosine (локально) == Pinecone: {top_cosine == pinecone_top}")
# For unit vectors ||a - b||^2 = 2 - 2 * cos(a, b); the deviation should be ~0
print(f"   max |L2^2 - (2 - 2*cos)|: {np.max(np.abs(l2 ** 2 - (2 - 2 * cosine))):.2e}")
