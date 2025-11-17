import ast
import json
import os

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss


# ---------- 1. Load data ----------
script_dir = os.path.dirname(__file__)
project_root = os.path.abspath(os.path.join(script_dir, ".."))
movies_path = os.path.join(project_root, "data", "tmdb_5000_movies.csv")
credits_path = os.path.join(project_root, "data", "tmdb_5000_credits.csv")

movies_df = pd.read_csv(movies_path)
credits_df = pd.read_csv(credits_path)


movies_df["id"] = movies_df["id"].astype(int)
credits_df["movie_id"] = credits_df["movie_id"].astype(int)

# ---------- 2. Merge on movie id/title ----------
merged_df = movies_df.merge(
    credits_df,
    left_on=["id", "title"],
    right_on=["movie_id", "title"],
    how="inner"
)

merged_df = merged_df.drop_duplicates(subset=["id"]).reset_index(drop=True)

print(f"Merged rows: {len(merged_df)}")



def parse_json_column(val):
    
    if pd.isna(val):
        return []
    if isinstance(val, list):
        return val
    try:
        return ast.literal_eval(val)
    except (ValueError, SyntaxError):
        try:
            return json.loads(val)
        except Exception:
            return []


def extract_names(list_of_dicts, key="name"):
  
    names = []
    for item in list_of_dicts:
        if isinstance(item, dict) and key in item:
            names.append(str(item[key]))
    return names


def get_top_cast_names(cast_str, top_k=5):
    
    cast_list = parse_json_column(cast_str)
    names = [c.get("name", "") for c in cast_list[:top_k] if isinstance(c, dict)]
    return names


def get_director_names(crew_str):
    
    crew_list = parse_json_column(crew_str)
    directors = [
        c.get("name", "")
        for c in crew_list
        if isinstance(c, dict) and c.get("job") == "Director"
    ]
    return directors



def build_movie_sentence(row):
    title = str(row.get("title", ""))
    overview = str(row.get("overview", ""))
    tagline = str(row.get("tagline", ""))
    release_date = str(row.get("release_date", ""))
    original_language = str(row.get("original_language", ""))

    genres = extract_names(parse_json_column(row.get("genres", "[]")))
    genres_str = ", ".join(genres)

    keywords = extract_names(parse_json_column(row.get("keywords", "[]")))
    keywords_str = ", ".join(keywords)

    prod_companies = extract_names(parse_json_column(row.get("production_companies", "[]")))
    prod_companies_str = ", ".join(prod_companies)

    cast_names = get_top_cast_names(row.get("cast", "[]"), top_k=5)
    cast_str = ", ".join(cast_names)

    directors = get_director_names(row.get("crew", "[]"))
    directors_str = ", ".join(directors)


    sentence = (
        f"Title: {title}. "
        f"Tagline: {tagline}. "
        f"Overview: {overview}. "
        f"Release date: {release_date}. "
        f"Original language: {original_language}. "
        f"Genres: {genres_str}. "
        f"Keywords: {keywords_str}. "
        f"Production companies: {prod_companies_str}. "
        f"Main cast: {cast_str}. "
        f"Director: {directors_str}."
    )

    return sentence


merged_df["movie_text"] = merged_df.apply(build_movie_sentence, axis=1)

def extract_genre_names(genres_col):
    genres = extract_names(parse_json_column(genres_col))
    return ", ".join(genres)

merged_df["genres_str"] = merged_df["genres"].apply(extract_genre_names)

print("Example movie_text:\n")
print(merged_df["movie_text"].iloc[0])
print("\n------\n")



model_name = "sentence-transformers/all-MiniLM-L6-v2"
embedder = SentenceTransformer(model_name)

sentences = merged_df["movie_text"].tolist()
print(f"Encoding {len(sentences)} movies...")

embeddings = embedder.encode(
    sentences,
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True  
)

print("Embeddings shape:", embeddings.shape)


d = embeddings.shape[1]

index = faiss.IndexFlatIP(d)
index.add(embeddings)

print("FAISS index size:", index.ntotal)

backend_dir = os.path.join(project_root, "backend")
os.makedirs(backend_dir, exist_ok=True)

index_path = os.path.join(backend_dir, "tmdb_movies_faiss.index")
faiss.write_index(index, index_path)

print(f"FAISS index saved to: {index_path}")

metadata_df = merged_df[["id", "title", "movie_text", "release_date", "genres_str"]].copy()
metadata_path = os.path.join(backend_dir, "tmdb_movies_metadata.parquet")
metadata_df.to_parquet(metadata_path, index=False)

print(f"Metadata saved to: {metadata_path}")
