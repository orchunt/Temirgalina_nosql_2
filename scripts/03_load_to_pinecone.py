# scripts/03_load_to_pinecone.py
import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200   # Pinecone рекомендує батчі до 200 векторів

# Ініціалізація клієнта
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# Створюємо індекс (якщо не існує)
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric="cosine",
        # The Starter plan only allows serverless indexes in AWS us-east-1
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    for _ in range(120):
        if pc.describe_index(INDEX_NAME).status["ready"]:
            break
        time.sleep(2)
    else:
        raise TimeoutError(INDEX_NAME)
    print(f"Індекс {INDEX_NAME} створено.")
else:
    print(f"Індекс {INDEX_NAME} вже існує.")

index = pc.Index(INDEX_NAME)

df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)
if len(df) != len(embeddings):
    raise ValueError(
        f"Кількість статей ({len(df)}) не збігається з кількістю ембеддингів ({len(embeddings)})"
    )
if embeddings.shape[1] != VECTOR_DIM:
    raise ValueError(f"Очікувана розмірність {VECTOR_DIM}, отримано {embeddings.shape[1]}")

for start in tqdm(range(0, len(df), BATCH_SIZE), desc="Завантажуємо в Pinecone"):
    batch = df.iloc[start : start + BATCH_SIZE]
    vectors = []
    for offset, row in enumerate(batch.itertuples(index=False)):
        i = start + offset
        vectors.append({
            "id": f"paper_{i}",
            "values": embeddings[i].tolist(),
            "metadata": {
                "arxiv_id": row.id,
                "title":    row.title,
                "abstract": row.abstract[:500],
                "authors":  row.authors[:200],
                "year":     int(row.year),   # numpy ints are not valid metadata values
                "category": row.category,
            },
        })
    index.upsert(vectors=vectors)

# Index statistics are eventually consistent: wait until all vectors are counted
total = 0
for _ in range(30):
    total = index.describe_index_stats().total_vector_count
    if total >= len(df):
        break
    time.sleep(2)

if total != len(df):
    raise RuntimeError(f"Очікувалось {len(df)}, індекс містить {total}")
print(f"Векторів в індексі {INDEX_NAME}: {total}")
