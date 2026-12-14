"""Sanity-check chunks.csv and embeddings.npy. Run: python check.py"""
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

chunks = pd.read_csv("chunks.csv")
emb = np.load("embeddings.npy")
model = SentenceTransformer("all-MiniLM-L6-v2")

# 1. Basic shape and content
print("Passages:", len(chunks), "| Embeddings:", emb.shape)
print("Row counts match:", len(chunks) == len(emb))
print("No broken values:", bool(np.isfinite(emb).all()))
print("All length 1:", bool(np.allclose(np.linalg.norm(emb, axis=1), 1, atol=1e-3)))
dates = pd.to_datetime(chunks["date"], errors="coerce")
print("Dates:", dates.min(), "to", dates.max(), "| unreadable:", dates.isna().sum())

# 2. Do the rows line up? Re-embed random passages and compare.
rows = chunks.sample(min(20, len(chunks)), random_state=1).index
again = model.encode(chunks.loc[rows, "text"].tolist(), normalize_embeddings=True)
similarity = (again * emb[rows]).sum(axis=1)
print(f"Alignment (should be about 1.00): lowest {similarity.min():.3f}")

# 3. Does search by meaning work?
for query in ["climate change risks for banks", "inflation is too high", "digital euro"]:
    scores = emb @ model.encode(query, normalize_embeddings=True)
    print(f"\n=== {query}")
    for i in np.argsort(-scores)[:3]:
        print(f"{scores[i]:.2f}  {str(chunks.date[i])[:10]}  {chunks.text[i][:200]}")
