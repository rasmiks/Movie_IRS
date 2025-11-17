import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))  
BACKEND_DIR = os.path.dirname(__file__)

FAISS_INDEX_PATH = os.path.join(BACKEND_DIR, "tmdb_movies_faiss.index")  
METADATA_PARQUET_PATH = os.path.join(BACKEND_DIR, "tmdb_movies_metadata.parquet")

# Models
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CLARIFIER_MODEL = "t5-small"

# Retrieval parameters
TOP_K_STAGE1 = 50    # how many candidates to retrieve from FAISS
TOP_K_RETURN = 10    # how many final results to return to UI

# Flask
FLASK_HOST = "127.0.0.1"
FLASK_PORT = 5001
DEBUG = True

# Database (backend/db.py uses a movies.db in same folder by default)
SQLITE_PATH = os.path.join(BACKEND_DIR, "movies.db")

# Reranker batch size
RERANKER_BATCH_SIZE = 32
