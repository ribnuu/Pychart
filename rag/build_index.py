import os
import json
from pathlib import Path

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]          # debug_tutor/
DATA_PATH = ROOT / "data" / "train.jsonl"
OUT_INDEX = ROOT / "rag" / "index.faiss"
OUT_META  = ROOT / "rag" / "meta.json"


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_doc(r: dict) -> str:
    # Your train keys: id, input, output, buggy_code, fixed_code, error_message, explanation_steps
    return (
        "BUGGY_CODE:\n" + r.get("buggy_code", "") + "\n\n"
        "ERROR_MESSAGE:\n" + r.get("error_message", "") + "\n\n"
        "FIXED_CODE:\n" + r.get("fixed_code", "") + "\n\n"
        "EXPLANATION_STEPS:\n" + r.get("explanation_steps", "")
    )


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing train file: {DATA_PATH}")

    print(f"Loading: {DATA_PATH}")
    train_rows = load_jsonl(DATA_PATH)
    print("train rows:", len(train_rows))

    docs = [build_doc(r) for r in train_rows]
    ids  = [r.get("id", i) for i, r in enumerate(train_rows)]

    print("Loading embedder...")
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    print("Encoding docs (this may take 1-3 minutes)...")
    emb = embedder.encode(
        docs,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype("float32")

    print("Embeddings shape:", emb.shape)  # (N, 384)

    # FAISS index for cosine similarity:
    # If embeddings normalized, cosine similarity == inner product
    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb)

    OUT_INDEX.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(OUT_INDEX))
    print("Saved:", OUT_INDEX)

    meta = []
    for i, r in enumerate(train_rows):
        meta.append({
            "faiss_row": i,
            "id": r.get("id", ids[i]),
            "buggy_code": r.get("buggy_code", ""),
            "error_message": r.get("error_message", ""),
            "fixed_code": r.get("fixed_code", ""),
            "explanation_steps": r.get("explanation_steps", ""),
        })

    with OUT_META.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("Saved:", OUT_META)
    print("DONE ✅")


if __name__ == "__main__":
    main()
