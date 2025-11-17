

import faiss
import os
import numpy as np
from .config import FAISS_INDEX_PATH, TOP_K_STAGE1
from typing import List, Tuple

_index = None


def load_index(index_path: str = None):
    global _index
    if _index is None:
        p = index_path or FAISS_INDEX_PATH
        if not os.path.exists(p):
            raise FileNotFoundError(f"FAISS index not found at: {p}")
        _index = faiss.read_index(p)
    return _index


def search(query_embedding: np.ndarray, top_k: int = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    query_embedding: np.ndarray shape (d,) or (1, d)
    Returns (scores, indices) shaped (1, top_k)
    """
    index = load_index()
    k = top_k or TOP_K_STAGE1
    # ensure shape (1,d)
    if query_embedding.ndim == 1:
        q = query_embedding.reshape(1, -1)
    else:
        q = query_embedding
    # FAISS IndexFlatIP returns inner product scores; for normalized vectors this is cosine similarity.
    D, I = index.search(q.astype(np.float32), k)
    return D, I
