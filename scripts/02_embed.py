# scripts/02_embed.py
import os
import numpy as np
import pandas as pd
from corpus import encoder

INPUT_PARQUET = "data/arxiv_subset.parquet"
OUTPUT_EMBEDDINGS = "embeddings/embeddings.npy"
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "8"))

df = pd.read_parquet(INPUT_PARQUET)

# SPECTER2 is trained on inputs of the form "title [SEP] abstract"
texts = (df["title"] + " [SEP] " + df["abstract"]).tolist()

model = encoder(MODEL_NAME)

embeddings = model.encode(
    texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    normalize_embeddings=True,  # unit length: cosine similarity == dot product
)
embeddings = np.asarray(embeddings, dtype=np.float32)

if embeddings.shape != (len(df), 768) or not np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-5):
    raise ValueError("Перевірте розмірність та норми векторів")
print(f"Оброблено текстів: {len(texts)}")
print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
print(f"Норма першого ембеддингу: {np.linalg.norm(embeddings[0]):.6f}")

os.makedirs(os.path.dirname(OUTPUT_EMBEDDINGS), exist_ok=True)
np.save(OUTPUT_EMBEDDINGS, embeddings)
print(f"Збережено в {OUTPUT_EMBEDDINGS}")
