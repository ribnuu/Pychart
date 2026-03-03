import json
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]  # debug_tutor/
INDEX_PATH = ROOT / "rag" / "index.faiss"
META_PATH  = ROOT / "rag" / "meta.json"

# Load once (cached globally)
_embedder = None
_index = None
_meta = None


def load_resources():
    global _embedder, _index, _meta

    if _embedder is None:
        _embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    if _index is None:
        if not INDEX_PATH.exists():
            raise FileNotFoundError(f"Missing FAISS index: {INDEX_PATH}")
        _index = faiss.read_index(str(INDEX_PATH))

    if _meta is None:
        if not META_PATH.exists():
            raise FileNotFoundError(f"Missing meta file: {META_PATH}")
        with META_PATH.open("r", encoding="utf-8") as f:
            _meta = json.load(f)

    return _embedder, _index, _meta


def build_query_text(buggy_code: str, error_message: str) -> str:
    return f"BUGGY_CODE:\n{buggy_code}\n\nERROR_MESSAGE:\n{error_message}"


def retrieve(buggy_code: str, error_message: str, k: int = 5):
    embedder, index, meta = load_resources()

    query_text = build_query_text(buggy_code, error_message)

    q = embedder.encode(
        [query_text],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    # FAISS search returns (scores, indices)
    scores, idxs = index.search(q, k)

    results = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx == -1:
            continue
        item = meta[idx]
        results.append({
            "score": float(score),
            "id": item.get("id"),
            "buggy_code": item.get("buggy_code", ""),
            "error_message": item.get("error_message", ""),
            "fixed_code": item.get("fixed_code", ""),
            "explanation_steps": item.get("explanation_steps", ""),
        })

    return results
