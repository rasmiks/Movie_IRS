import sqlite3
from typing import List, Dict, Any, Iterable, Optional
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "movies.db")



def get_connection() -> sqlite3.Connection:
    """
    Get a SQLite connection.
    - row_factory is set to sqlite3.Row so we can access columns by name.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """
    Initialize the SQLite database.
    Creates tables if they don't exist.
    You can extend this later for feedback logs etc.
    """
    conn = get_connection()
    cur = conn.cursor()

    # Main movies table
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS movies (
            id INTEGER PRIMARY KEY,
            title TEXT,
            original_title TEXT,
            overview TEXT,
            tagline TEXT,
            genres TEXT,
            keywords TEXT,
            cast TEXT,
            director TEXT,
            release_date TEXT,
            original_language TEXT,
            runtime REAL,
            vote_average REAL,
            vote_count INTEGER,
            popularity REAL,
            movie_text TEXT
        );
        """
    )

    # Example: logs table for queries / clicks (we can use later)
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS query_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            query TEXT,
            clarifying_question TEXT,
            chosen_clarification TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS click_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            query TEXT,
            movie_id INTEGER,
            rank INTEGER,
            source TEXT,  -- e.g. 'faiss+rerank'
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    conn.commit()
    conn.close()



def bulk_upsert_movies(movies: Iterable[Dict[str, Any]]) -> None:
    """
    Insert or update many movies into the 'movies' table.

    Each 'movie' dict is expected to contain keys:
        id, title, original_title, overview, tagline, genres, keywords,
        cast, director, release_date, original_language, runtime,
        vote_average, vote_count, popularity, movie_text

    Only 'id' is mandatory; everything else can be None.
    """
    conn = get_connection()
    cur = conn.cursor()

    # SQLite UPSERT with ON CONFLICT(id) DO UPDATE
    sql = """
        INSERT INTO movies (
            id, title, original_title, overview, tagline, genres, keywords,
            cast, director, release_date, original_language, runtime,
            vote_average, vote_count, popularity, movie_text
        ) VALUES (
            :id, :title, :original_title, :overview, :tagline, :genres, :keywords,
            :cast, :director, :release_date, :original_language, :runtime,
            :vote_average, :vote_count, :popularity, :movie_text
        )
        ON CONFLICT(id) DO UPDATE SET
            title = excluded.title,
            original_title = excluded.original_title,
            overview = excluded.overview,
            tagline = excluded.tagline,
            genres = excluded.genres,
            keywords = excluded.keywords,
            cast = excluded.cast,
            director = excluded.director,
            release_date = excluded.release_date,
            original_language = excluded.original_language,
            runtime = excluded.runtime,
            vote_average = excluded.vote_average,
            vote_count = excluded.vote_count,
            popularity = excluded.popularity,
            movie_text = excluded.movie_text;
    """

    # Ensure we only pass the expected keys to avoid KeyError
    cleaned_movies = []
    for m in movies:
        cleaned_movies.append({
            "id": m.get("id"),
            "title": m.get("title"),
            "original_title": m.get("original_title"),
            "overview": m.get("overview"),
            "tagline": m.get("tagline"),
            "genres": m.get("genres"),
            "keywords": m.get("keywords"),
            "cast": m.get("cast"),
            "director": m.get("director"),
            "release_date": m.get("release_date"),
            "original_language": m.get("original_language"),
            "runtime": m.get("runtime"),
            "vote_average": m.get("vote_average"),
            "vote_count": m.get("vote_count"),
            "popularity": m.get("popularity"),
            "movie_text": m.get("movie_text"),
        })

    cur.executemany(sql, cleaned_movies)
    conn.commit()
    conn.close()



def get_movies_by_ids(ids: List[int]) -> List[Dict[str, Any]]:
    """
    Fetch movie metadata for a list of IDs, in the same order as 'ids'.

    Returns a list of dicts, one per movie ID found.
    """
    if not ids:
        return []

    conn = get_connection()
    cur = conn.cursor()

    placeholders = ",".join("?" for _ in ids)
    cur.execute(f"SELECT * FROM movies WHERE id IN ({placeholders})", ids)
    rows = cur.fetchall()
    conn.close()

    # Map by id for order preservation
    by_id = {row["id"]: dict(row) for row in rows}
    ordered = [by_id[m_id] for m_id in ids if m_id in by_id]
    return ordered



def log_query(
    query: str,
    clarifying_question: Optional[str] = None,
    chosen_clarification: Optional[str] = None,
) -> None:
    """
    Log user query and any clarifying question asked/answered.
    """
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO query_logs (query, clarifying_question, chosen_clarification)
        VALUES (?, ?, ?);
        """,
        (query, clarifying_question, chosen_clarification),
    )
    conn.commit()
    conn.close()


def log_click(
    query: str,
    movie_id: int,
    rank: int,
    source: str = "faiss+rerank",
) -> None:
    """
    Log which movie user clicked for which query, at what rank.
    """
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO click_logs (query, movie_id, rank, source)
        VALUES (?, ?, ?, ?);
        """,
        (query, movie_id, rank, source),
    )
    conn.commit()
    conn.close()
