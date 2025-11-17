

from sentence_transformers import SentenceTransformer
import numpy as np
import threading
from typing import List, Sequence, Optional
from .config import EMBEDDING_MODEL

_model = None
_model_lock = threading.Lock()


def get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def encode(texts: Sequence[str], batch_size: int = 64, normalize: bool = True) -> np.ndarray:
    """
    Encode a list of texts to a numpy array of embeddings.
    If normalize=True, returns l2-normalized vectors (suitable for IndexFlatIP).
    """
    model = get_model()
    emb = model.encode(list(texts), batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False)
    if normalize:
        # l2 normalize
        norms = (emb ** 2).sum(axis=1, keepdims=True) ** 0.5
        norms[norms == 0] = 1.0
        emb = emb / norms
    return emb
