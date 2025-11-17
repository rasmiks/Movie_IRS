
from typing import List, Tuple
from .config import RERANKER_MODEL, RERANKER_BATCH_SIZE
import numpy as np
from sentence_transformers import CrossEncoder

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# try:
#     # cross-encoder package offers handy CrossEncoder class
#     from cross_encoder import CrossEncoder
#     _use_crossencoder_pkg = True
# except Exception:
#     _use_crossencoder_pkg = False

_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL, device="cpu")
    return _reranker


def rerank(query: str, candidates: List[dict]) -> List[Tuple[dict, float]]:
    """
    candidates: list of dicts with at least 'movie_text' and 'id' fields (movie_text used for scoring)
    Returns list of (candidate_dict, score) sorted by score desc
    """
    if not candidates:
        return []

    reranker = get_reranker()

    # prepare pairs for cross-encoder: (query, doc_text)
    pairs = [(query, c["movie_text"]) for c in candidates]

    # CrossEncoder can score list of pairs; it returns list of floats
    scores = reranker.predict(pairs, batch_size=RERANKER_BATCH_SIZE)
    # attach scores
    results = []
    for c, s in zip(candidates, scores):
        results.append((c, float(s)))

    results.sort(key=lambda x: x[1], reverse=True)
    return results
