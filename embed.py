"""Embed the cleaned speeches with two models.

Run:    python embed.py                 (expects clean.csv in the same folder)
Output: app/chunks.csv, app/embeddings_minilm.npy, app/embeddings_bge-small.npy
If interrupted, run it again: finished parts are skipped.
"""
import hashlib
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

INPUT = "clean.csv"
OUT = Path("app")
MODELS = {"minilm": "all-MiniLM-L6-v2", "bge-small": "BAAI/bge-small-en-v1.5"}
MAX_WORDS, PART_SIZE, BATCH_SIZE = 150, 500, 16


def split_passages(text):
    """Group whole sentences into passages of roughly MAX_WORDS words."""
    current, count = [], 0
    for sentence in re.split(r"(?<=[.!?])\s+", str(text)):
        n = len(sentence.split())
        if current and count + n > MAX_WORDS:
            yield " ".join(current)
            current, count = [], 0
        current.append(sentence)
        count += n
    if count >= 20:  # drop tiny leftovers
        yield " ".join(current)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT)
    chunks = pd.DataFrame([
        {"speech_id": i, "date": s["date"], "speakers": s["speakers"], "title": s["title"], "text": p}
        for i, s in enumerate(df.to_dict("records"))
        for p in split_passages(s["contents"])
    ])
    chunks.to_csv(OUT / "chunks.csv", index=False)
    texts = chunks["text"].tolist()
    fingerprint = hashlib.md5("".join(texts).encode()).hexdigest()[:8]  # avoids reusing stale parts
    print(f"{len(df)} speeches, {len(texts)} passages")

    for name, model_id in MODELS.items():
        model = SentenceTransformer(model_id)
        parts = OUT / f"parts_{name}_{fingerprint}"
        parts.mkdir(exist_ok=True)
        total = -(-len(texts) // PART_SIZE)
        started, done = time.time(), 0
        print(f"\n{name} on {model.device}: {total} parts", flush=True)

        for i in range(total):
            part = parts / f"{i:04d}.npy"
            if part.exists():
                continue
            batch = texts[i * PART_SIZE:(i + 1) * PART_SIZE]
            np.save(part, model.encode(batch, batch_size=BATCH_SIZE, normalize_embeddings=True))
            done += 1
            left = (time.time() - started) / done * (total - i - 1) / 60
            print(f"{name}: part {i + 1}/{total}, about {left:.0f} min left", flush=True)

        emb = np.vstack([np.load(parts / f"{i:04d}.npy") for i in range(total)])
        np.save(OUT / f"embeddings_{name}.npy", emb)
        print(f"{name} done: {emb.shape}")


if __name__ == "__main__":
    main()