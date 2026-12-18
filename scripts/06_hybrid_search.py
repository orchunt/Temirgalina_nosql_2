# scripts/06_hybrid_search.py
import os
from functools import lru_cache
import re
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from corpus import encoder
from rank_bm25 import BM25Okapi

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10   # беремо ширше, щоб RRF міг переранжувати

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = encoder(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)

SHOW_K = 5    # how many results are printed per method
RRF_K = 60    # standard smoothing constant of Reciprocal Rank Fusion

# Авторів показуємо лише для перевірки результатів.
BM25_FIELDS = ["title", "abstract"]


def tokenize(text: str) -> list[str]:
    """Lowercase and split into alphanumeric tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


corpus_tokens = [
    tokenize(" ".join(str(row[field]) for field in BM25_FIELDS))
    for _, row in df.iterrows()
]
bm25 = BM25Okapi(corpus_tokens)


def bm25_search(query: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
    """Return (row number, BM25 score) pairs, best first; documents with zero score are dropped."""
    scores = bm25.get_scores(tokenize(query))
    order = np.argsort(-scores)[:top_k]
    return [(int(i), float(scores[i])) for i in order if scores[i] > 0]


@lru_cache(maxsize=8)
def vector_search(query: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
    """Return (row number, cosine score) pairs from Pinecone, best first."""
    query_vec = model.encode(query, normalize_embeddings=True)
    result = index.query(vector=np.asarray(query_vec).tolist(), top_k=top_k)
    return [(int(match.id.split("_")[1]), float(match.score)) for match in result.matches]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Fuse ranked lists: score(d) = sum over lists of 1 / (k + rank of d in the list).

    Ranks start at 1; a document missing from a list contributes nothing for that list.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


def hybrid_search(query: str, top_k: int = SHOW_K, k: int = RRF_K) -> list[tuple[int, float]]:
    """BM25 + vector search fused with RRF; returns (row number, RRF score) pairs."""
    bm25_docs = [doc for doc, _ in bm25_search(query)]
    vector_docs = [doc for doc, _ in vector_search(query)]
    return reciprocal_rank_fusion([bm25_docs, vector_docs], k=k)[:top_k]


def print_results(title: str, results: list[tuple[int, float]], score_name: str) -> None:
    print(f"--- {title} ---")
    if not results:
        print("   (немає результатів)")
    for rank, (doc, score) in enumerate(results, start=1):
        row = df.iloc[doc]
        print(f"{rank}. [{score_name}={score:.4f}] {row['title']}")
        print(f"   {row['authors'][:80]} | {row['category']}, {row['year']}")


summary = []
DEMO_QUERIES = [
    ("точний термін", "BERT fine-tuning"),
    ("ім'я автора", "Yann LeCun convolutional networks"),
    ("перефразування", "making computers understand human emotions from text"),
]

for kind, query in DEMO_QUERIES:
    print("\n" + "=" * 70)
    print(f"Запит ({kind}): \"{query}\"")
    print("=" * 70)

    bm25_top = bm25_search(query)[:SHOW_K]
    vector_top = vector_search(query)[:SHOW_K]
    hybrid_top = hybrid_search(query)

    print_results("BM25", bm25_top, "bm25")
    print_results("Векторний пошук (Pinecone)", vector_top, "cos")
    print_results(f"Гібридний пошук (RRF, k={RRF_K})", hybrid_top, "rrf")

    def leader(items):
        return df.iloc[items[0][0]]["title"] if items else "—"
    summary.append([query, leader(bm25_top), leader(vector_top), leader(hybrid_top)])
    hybrid_docs = [doc for doc, _ in hybrid_top]
    bm25_docs = {doc for doc, _ in bm25_top}
    vector_docs = {doc for doc, _ in vector_top}
    print(f"\nУ топ-{SHOW_K} гібридного: з топ-{SHOW_K} обох методів — "
          f"{sum(1 for d in hybrid_docs if d in bm25_docs and d in vector_docs)}, "
          f"лише з BM25 — {sum(1 for d in hybrid_docs if d in bm25_docs and d not in vector_docs)}, "
          f"лише з векторного — {sum(1 for d in hybrid_docs if d in vector_docs and d not in bm25_docs)}, "
          f"з жодного топ-{SHOW_K} — "
          f"{sum(1 for d in hybrid_docs if d not in bm25_docs and d not in vector_docs)}")

    # Effect of the RRF constant: k=1 rewards the very first places much more than k=60
    sharp_docs = [doc for doc, _ in hybrid_search(query, k=1)]
    print(f"Порядок рядків при k={RRF_K}: {hybrid_docs}")
    print(f"Порядок рядків при k=1:  {sharp_docs}")

from pathlib import Path
import json
Path("results").mkdir(exist_ok=True)
Path("results/leaders.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
