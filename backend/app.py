
import os
import json
from flask import Flask, request, jsonify
from .config import FLASK_HOST, FLASK_PORT, DEBUG, TOP_K_STAGE1, TOP_K_RETURN, METADATA_PARQUET_PATH
from .clarifier import needs_clarification, generate_question
from .embedder import encode
from .retriever import search as faiss_search
from .reranker import rerank
from . import db
import pandas as pd
import ast

app = Flask(__name__)


def extract_genre_names_from_json(genres_json_str):
    """
    Extract just the genre names from a JSON string like:
    '[{"id": 28, "name": "Action"}, {"id": 53, "name": "Thriller"}]'
    Returns comma-separated string: "Action, Thriller"
    """
    if not genres_json_str:
        return ""
    try:
        # Try to parse as JSON/list
        if isinstance(genres_json_str, str):
            genres_list = ast.literal_eval(genres_json_str)
        else:
            genres_list = genres_json_str
        
        if isinstance(genres_list, list):
            names = [g.get("name", "") for g in genres_list if isinstance(g, dict) and "name" in g]
            return ", ".join(names)
    except Exception:
        pass
    return str(genres_json_str) if genres_json_str else ""


def find_movie_by_title(title: str):
   
    conn = db.get_connection()
    cur = conn.cursor()
    # Use LIKE for fuzzy matching
    cur.execute("SELECT * FROM movies WHERE LOWER(title) LIKE LOWER(?) ORDER BY popularity DESC LIMIT 1", 
                (f"%{title}%",))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def safe_import_movies_by_index_positions(idx_array):
    try:
        if METADATA_PARQUET_PATH and os.path.exists(METADATA_PARQUET_PATH):
            md = pd.read_parquet(METADATA_PARQUET_PATH)
            cols = [c for c in ["id", "movie_text", "title", "release_date", "genres_str"] if c in md.columns]
            rows_list = md[cols].to_dict(orient="records")
            return rows_list
    except Exception:
        pass

    conn = db.get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, movie_text, title, release_date, genres FROM movies ORDER BY rowid")
    rows = cur.fetchall()
    conn.close()
    # convert to list of dicts
    rows_list = [dict(r) for r in rows]
    for row in rows_list:
        if "genres" in row:
            row["genres_str"] = extract_genre_names_from_json(row["genres"])
    return rows_list


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/search", methods=["POST"])
def search_route():
    """
    POST /search
    Body: {"query": "...", "filters": {"genres":[..], "year_from":.., "year_to":..}, "user_id": "..."}
    Response:
      - If clarification needed: {"clarify": true, "question": "...", "reason": "..."}
      - Else: {"clarify": false, "query_id": <int>, "results": [ ... ]}
    """
    payload = request.get_json(force=True)
    query = payload.get("query", "")
    filters = payload.get("filters", {}) or {}

    clarify_needed, reason = needs_clarification(query)
    if clarify_needed:
        question = generate_question(query, reason=reason)
        db.log_query(query=query, clarifying_question=question)
        return jsonify({"clarify": True, "question": question, "reason": reason}), 200

    q_emb = encode([query], batch_size=8, normalize=True)[0]  # single vector

    D, I = faiss_search(q_emb.reshape(1, -1), top_k=TOP_K_STAGE1)
    # D shape (1, k), I shape (1,k)
    scores = D[0].tolist()
    indices = I[0].tolist()

    
    rows_list = safe_import_movies_by_index_positions(indices)  
    pos_to_movie = {pos: rows_list[pos] for pos in range(len(rows_list)) if pos < len(rows_list)}

    candidates = []
    for pos, sc in zip(indices, scores):
        movie = pos_to_movie.get(pos)
        if movie:
            candidate = {
                "id": movie["id"],
                "title": movie.get("title"),
                "movie_text": movie.get("movie_text"),
                "release_date": movie.get("release_date"),
                "genres": movie.get("genres_str"),
                "stage1_score": float(sc)
            }
            candidates.append(candidate)
       
    def apply_filters(cands):
        if not filters:
            return cands
        out = []
        for c in cands:
            ok = True
            gfilter = filters.get("genres")
            if gfilter:
                genres_text = c.get("genres") or ""
                for g in gfilter:
                    if g.lower() not in genres_text.lower():
                        ok = False
                        break
            year_from = filters.get("year_from")
            year_to = filters.get("year_to")
            if (year_from or year_to) and c.get("release_date"):
                try:
                    rd = str(c.get("release_date"))
                    yr = int(rd.split("-")[0])
                except Exception:
                    try:
                        yr = int(str(c.get("release_date"))[:4])
                    except Exception:
                        yr = None
                if yr is not None:
                    if year_from and yr < year_from:
                        ok = False
                    if year_to and yr > year_to:
                        ok = False
            if ok:
                out.append(c)
        return out

    candidates = apply_filters(candidates)

    reranked = rerank(query, candidates) 
    final = []
    for rank, (cand, score) in enumerate(reranked[:TOP_K_RETURN], start=1):
        final.append({
            "rank": rank,
            "id": cand["id"],
            "title": cand.get("title"),
            "release_date": cand.get("release_date"),
            "genres": cand.get("genres"),
            "stage1_score": cand.get("stage1_score"),
            "rerank_score": score,
            "snippet": (cand.get("movie_text") or "")[:400]
        })

    db.log_query(query=query, clarifying_question=None, chosen_clarification=None)

    return jsonify({"clarify": False, "results": final}), 200


@app.route("/clarify", methods=["POST"])
def clarify_route():
    """
    Endpoint to post a chosen clarification for a previous query.
    Body: {"original_query": "...", "clarification_text": "..."}
    The backend will combine them and run a search.
    """
    payload = request.get_json(force=True)
    original = payload.get("original_query", "")
    clarification = payload.get("clarification_text", "")

    combined = f"{original} {clarification}".strip()
    q_emb = encode([combined], batch_size=8, normalize=True)[0]
    D, I = faiss_search(q_emb.reshape(1, -1), top_k=TOP_K_STAGE1)
    scores = D[0].tolist()
    indices = I[0].tolist()

    rows_list = safe_import_movies_by_index_positions(indices)
    pos_to_movie = {pos: rows_list[pos] for pos in range(len(rows_list)) if pos < len(rows_list)}

    candidates = []
    for pos, sc in zip(indices, scores):
        movie = pos_to_movie.get(pos)
        if movie:
            candidate = {
                "id": movie["id"],
                "title": movie.get("title"),
                "movie_text": movie.get("movie_text"),
                "release_date": movie.get("release_date"),
                "genres": movie.get("genres_str"),
                "stage1_score": float(sc)
            }
            candidates.append(candidate)

    reranked = rerank(combined, candidates)
    final = []
    for rank, (cand, score) in enumerate(reranked[:TOP_K_RETURN], start=1):
        final.append({
            "rank": rank,
            "id": cand["id"],
            "title": cand.get("title"),
            "release_date": cand.get("release_date"),
            "genres": cand.get("genres"),
            "stage1_score": cand.get("stage1_score"),
            "rerank_score": score,
            "snippet": (cand.get("movie_text") or "")[:400]
        })

    db.log_query(query=original, clarifying_question=None, chosen_clarification=clarification)

    return jsonify({"results": final}), 200


@app.route("/movie/<int:movie_id>", methods=["GET"])
def movie_details(movie_id):
    conn = db.get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM movies WHERE id = ?", (movie_id,))
    row = cur.fetchone()
    conn.close()
    if not row:
        return jsonify({"error": "movie not found"}), 404
    return jsonify(dict(row)), 200


@app.route("/log_click", methods=["POST"])
def log_click():
    payload = request.get_json(force=True)
    query = payload.get("query", "")
    movie_id = payload.get("movie_id")
    rank = payload.get("rank", None)
    db.log_click(query=query, movie_id=movie_id, rank=rank or -1)
    return jsonify({"status": "ok"}), 200


@app.route("/feedback", methods=["POST"])
def feedback():
    payload = request.get_json(force=True)
    query = payload.get("query", "")
    movie_id = payload.get("movie_id")
    rating = payload.get("rating")
    comment = payload.get("comment")
    db.log_click(query=query, movie_id=movie_id, rank=-1)
    print("FEEDBACK:", query, movie_id, rating, comment)
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    # Ensure DB is initialized
    db.init_db()
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=DEBUG)
