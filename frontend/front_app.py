

import streamlit as st
import requests
import os

BACKEND_URL = os.getenv("MOVIEMATCH_BACKEND", "http://127.0.0.1:5001")

# Custom CSS for a more colorful, minimal design
st.set_page_config(page_title="MovieMatch", layout="wide", initial_sidebar_state="collapsed")

# Custom CSS styling
st.markdown("""
<style>
    /* Main background */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    
    /* Results container styling */
    .result-card {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 12px;
        padding: 20px;
        margin: 15px 0;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
        color: #333;
        border-left: 5px solid #667eea;
    }
    
    .result-title {
        font-size: 1.3em;
        font-weight: bold;
        color: #667eea;
        margin-bottom: 10px;
    }
    
    .result-meta {
        display: flex;
        gap: 20px;
        margin: 10px 0;
        font-size: 0.95em;
        color: #666;
    }
    
    .badge {
        display: inline-block;
        background: #667eea;
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85em;
        font-weight: bold;
    }
    
    .score-badge {
        display: inline-block;
        background: #764ba2;
        color: white;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.9em;
        font-weight: bold;
        margin: 5px 5px 5px 0;
    }
    
    /* Snippet styling */
    .snippet {
        background: #f5f5f5;
        padding: 12px;
        border-radius: 8px;
        margin: 10px 0;
        line-height: 1.5;
        color: #333;
    }
    
    h1, h2 {
        color: white;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3);
    }
</style>
""", unsafe_allow_html=True)

st.title("🎬 MovieMatch")
st.markdown("**Your perfect movie, one search away**")

with st.sidebar:
    st.header("🔍 Filters")
    genre_input = st.text_input("Genre (comma separated)", value="")
    year_from = st.number_input("From year", min_value=1870, max_value=2100, value=1900)
    year_to = st.number_input("To year", min_value=1870, max_value=2100, value=2025)
    max_results = st.slider("Max results to show", 1, 20, 10)


query = st.text_input("Search movies with natural language", value="", key="query_box", placeholder="e.g., 'time travel sci-fi with a happy ending'")
col1, col2 = st.columns([4, 1])
with col2:
    search_btn = st.button("🔍 Search", use_container_width=True)

if search_btn:
    if not query.strip():
        st.warning("Please enter a search query.")
    else:
        filters = {}
        if genre_input.strip():
            filters["genres"] = [g.strip() for g in genre_input.split(",") if g.strip()]
        if year_from:
            filters["year_from"] = int(year_from)
        if year_to:
            filters["year_to"] = int(year_to)

        payload = {"query": query, "filters": filters}
        resp = requests.post(f"{BACKEND_URL}/search", json=payload, timeout=60)
        if resp.status_code != 200:
            st.error(f"Error from backend: {resp.status_code} {resp.text}")
        else:
            data = resp.json()
            
            # Handle specific movie queries
            if data.get("query_type") == "specific_movie":
                answer = data.get("answer")
                if answer:
                    st.markdown("---")
                    st.subheader(f"📽️ {data.get('movie_title', 'N/A')} ({data.get('release_year', 'N/A')})")
                    st.markdown(f"""
                    <div class="result-card">
                        <div class="snippet" style="background: #f5f5f5; padding: 15px; border-radius: 8px;">
                            {answer}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.warning(data.get("message", "Movie not found. Try another search."))
            elif data.get("clarify"):
                st.info("❓ " + data.get("question"))
                clarification = st.text_input("Your clarification (or pick 1/2/3)", key="clar_input")
                if st.button("Send clarification"):
                    c_payload = {"original_query": query, "clarification_text": clarification}
                    cresp = requests.post(f"{BACKEND_URL}/clarify", json=c_payload, timeout=60)
                    if cresp.status_code == 200:
                        results = cresp.json().get("results", [])
                        st.session_state["results"] = results
                    else:
                        st.error("Clarify call failed.")
            else:
                results = data.get("results", [])
                if results:
                    try:
                        results = sorted(results, key=lambda x: x.get("rerank_score", 0), reverse=True)
                    except Exception:
                        pass
                    for i, item in enumerate(results, start=1):
                        item["rank"] = i
                    st.session_state["results"] = results
                else:
                    st.warning("No results found. Try a different query.")

if "results" in st.session_state:
    st.markdown("---")
    st.subheader(f"✨ Found {len(st.session_state['results'])} Results")
    
    for r in st.session_state["results"][:max_results]:
        requests.post(f"{BACKEND_URL}/log_click", json={"query": query, "movie_id": r["id"], "rank": r["rank"]}, timeout=5)
        
        raw_snip = r.get("snippet", "No description available") or ""
        parts = [p.strip() for p in raw_snip.split('. ') if p.strip()]
        max_lines = 8
        parts = parts[:max_lines]
        def ensure_dot(s):
            return s if s.endswith(('.', '!', '?')) else s + '.'
        parts = [ensure_dot(p) for p in parts]
        snippet_html = "".join(f"<div class=\"snippet-line\">{p}</div>" for p in parts)

        st.markdown(f"""
        <div class="result-card">
            <div class="result-title">#{r.get('rank')} {r.get('title')} ({r.get('release_date', 'N/A')[:4]})</div>
            <div class="result-meta">
                <span class="badge">{r.get('genres', 'N/A')}</span>
            </div>
            <div class="snippet">{snippet_html}</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("")  # Spacing

st.markdown("---")


