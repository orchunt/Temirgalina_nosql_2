# scripts/05_chunking.py
import os
import re
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from corpus import encoder

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = encoder(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")

N_PAPERS = 30
CHUNK_SIZE = 50        # words per fixed-size chunk
CHUNK_OVERLAP = 10     # words shared by neighbouring fixed-size chunks
MAX_WORDS = 50         # upper bound for a semantic chunk
BATCH_SIZE = 100
TOP_K = 5
INDEX_FIXED = "arxiv-chunks-fixed"
INDEX_SEMANTIC = "arxiv-chunks-semantic"

# A sentence ends with . ! or ? followed by whitespace and a capital letter, digit or bracket
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")


def fixed_size_chunks(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into windows of `size` words; neighbouring windows share `overlap` words."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


def semantic_chunks(text: str, max_words: int = MAX_WORDS) -> list[str]:
    """Merge whole sentences into chunks of at most `max_words` words.

    A sentence is never cut: one that is longer than `max_words` becomes a chunk of its own.
    """
    chunks, current, current_len = [], [], 0
    for sentence in SENTENCE_BOUNDARY.split(text.strip()):
        n_words = len(sentence.split())
        if current and current_len + n_words > max_words:
            chunks.append(" ".join(current))
            current, current_len = [], 0
        current.append(sentence)
        current_len += n_words
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunk_records(papers: pd.DataFrame, chunker) -> list[dict]:
    """Apply a chunking function to every paper and attach the paper metadata to each chunk."""
    records = []
    for paper in papers.itertuples(index=False):
        for chunk_index, chunk_text in enumerate(chunker(paper.abstract)):
            records.append({
                "id": f"{paper.id}_chunk_{chunk_index}",
                "metadata": {
                    "arxiv_id":    paper.id,
                    "title":       paper.title,
                    "chunk_text":  chunk_text,
                    "chunk_index": chunk_index,
                    "year":        int(paper.year),
                    "category":    paper.category,
                },
            })
    return records


def describe_chunks(name: str, records: list[dict]) -> None:
    """Print size statistics and the share of chunks that break a sentence."""
    texts = [r["metadata"]["chunk_text"] for r in records]
    lengths = np.array([len(t.split()) for t in texts])
    cut_end = sum(1 for t in texts if not t.rstrip().endswith((".", "!", "?")))
    cut_start = sum(1 for r in records
                    if r["metadata"]["chunk_index"] > 0 and r["metadata"]["chunk_text"][:1].islower())
    print(f"{name}: чанків {len(texts)}, слів у чанку: середнє {lengths.mean():.1f}, "
          f"мін {lengths.min()}, макс {lengths.max()}")
    print(f"   без кінцевої пунктуації: {cut_end} ({cut_end / len(texts):.0%}), "
          f"після першого з малої літери: {cut_start} ({cut_start / len(texts):.0%})")


def get_or_create_index(name: str):
    """Create a serverless cosine index if it does not exist yet and return a handle to it."""
    if name not in pc.list_indexes().names():
        pc.create_index(
            name=name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        for _ in range(120):
            if pc.describe_index(name).status["ready"]:
                break
            time.sleep(2)
        else:
            raise TimeoutError(name)
    return pc.Index(name)


def upload_chunks(name: str, records: list[dict]):
    """Embed chunk texts and upsert them into the index in batches."""
    chunk_index = get_or_create_index(name)
    for start in tqdm(range(0, len(records), BATCH_SIZE), desc=f"Завантажуємо {name}"):
        batch = records[start : start + BATCH_SIZE]
        vectors = model.encode(
            [r["metadata"]["chunk_text"] for r in batch],
            normalize_embeddings=True,
            batch_size=int(os.getenv("EMBED_BATCH_SIZE", "8")),
            show_progress_bar=False,
        )
        chunk_index.upsert(vectors=[
            {"id": r["id"], "values": np.asarray(v).tolist(), "metadata": r["metadata"]}
            for r, v in zip(batch, vectors)
        ])
    # Index statistics are eventually consistent: wait until all chunks are searchable
    for _ in range(30):
        if chunk_index.describe_index_stats().total_vector_count >= len(records):
            break
        time.sleep(2)
    else:
        raise TimeoutError(name)
    print(f"{name}: {len(records)} чанків завантажено")
    return chunk_index


def search_chunks(chunk_index, query: str, top_k: int = TOP_K) -> None:
    """Search one chunk index and print the paper title and a fragment of each matched chunk."""
    query_vec = model.encode(query, normalize_embeddings=True)
    result = chunk_index.query(
        vector=np.asarray(query_vec).tolist(), top_k=top_k, include_metadata=True
    )
    for rank, match in enumerate(result.matches, start=1):
        meta = match.metadata
        print(f"{rank}. [score={match.score:.4f}] {meta['title']} "
              f"(чанк {int(meta['chunk_index'])})")
        print(f"   {meta['chunk_text'][:160]}...")


# ======================================================
# 1. The 30 papers with the longest abstracts (by word count)
# ======================================================
word_counts = df["abstract"].str.split().str.len()
longest = df.loc[word_counts.sort_values(ascending=False).head(N_PAPERS).index]
print(f"Вибрано статей: {len(longest)}, слів в анотації: "
      f"від {word_counts[longest.index].min()} до {word_counts[longest.index].max()}")

# ======================================================
# 2. Two chunking strategies
# ======================================================
fixed_records = build_chunk_records(longest, fixed_size_chunks)
semantic_records = build_chunk_records(longest, semantic_chunks)

print("\nСтатистика чанків:")
describe_chunks(f"Fixed-size ({CHUNK_SIZE} слів, overlap {CHUNK_OVERLAP})", fixed_records)
describe_chunks(f"Semantic (до {MAX_WORDS} слів)", semantic_records)

print("\nПриклад для першої статті:")
sample = longest.iloc[0]["abstract"]
for name, chunks in (("fixed", fixed_size_chunks(sample)), ("semantic", semantic_chunks(sample))):
    print(f"--- {name} ---")
    for i, chunk in enumerate(chunks[:3]):
        print(f"[{i}] {chunk}")

print(f"\nВплив overlap на кількість чанків (fixed-size, {CHUNK_SIZE} слів):")
total_words = int(word_counts[longest.index].sum())
for overlap in (0, 5, 10, 20, 25):
    n_chunks = sum(len(fixed_size_chunks(text, CHUNK_SIZE, overlap)) for text in longest["abstract"])
    stored_words = sum(len(c.split()) for text in longest["abstract"]
                       for c in fixed_size_chunks(text, CHUNK_SIZE, overlap))
    print(f"   overlap={overlap:>2}: чанків {n_chunks:>4}, "
          f"збережено слів {stored_words} ({stored_words / total_words:.2f}x від оригіналу)")

# ======================================================
# 3-5. Separate index per strategy, embeddings, batched upload
# ======================================================
print()
index_fixed = upload_chunks(INDEX_FIXED, fixed_records)
index_semantic = upload_chunks(INDEX_SEMANTIC, semantic_records)

# ======================================================
# 6. Search over chunks
# ======================================================
TEST_QUERIES = [
    "training neural networks with limited labeled data",
    "experimental results show improvement over state-of-the-art methods",
    "understanding natural language with large pretrained models",
]

for query in TEST_QUERIES:
    print("\n" + "=" * 70)
    print(f"Запит: \"{query}\"")
    print("=" * 70)
    print("--- Fixed-size ---")
    search_chunks(index_fixed, query)
    print("--- Semantic ---")
    search_chunks(index_semantic, query)
