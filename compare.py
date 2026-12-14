"""Show the top 5 passages per query for both models. Run: python compare.py > comparison.txt"""
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MODELS = {"minilm": "all-MiniLM-L6-v2", "bge-small": "BAAI/bge-small-en-v1.5"}
PREFIX = {"bge-small": "Represent this sentence for searching relevant passages: "}
QUERIES = ["climate change risks for banks", "inflation is too high", "digital euro",
           "lending to small businesses", "cyber attacks on the financial system"]

chunks = pd.read_csv("clean_run/chunks.csv")
for name, model_id in MODELS.items():
    model = SentenceTransformer(model_id)
    emb = np.load(f"clean_run/embeddings_{name}.npy")
    for query in QUERIES:
        vector = model.encode(PREFIX.get(name, "") + query, normalize_embeddings=True)
        print(f"\n=== {name}: {query}")
        for i in np.argsort(-(emb @ vector))[:5]:
            print("-", chunks.text[i][:250].encode("ascii", "replace").decode())
