from __future__ import annotations

from typing import Optional, Tuple

import pandas as pd
import requests
from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CSV_URL = "https://hiperc.buffalostate.edu/courses/movies_metadata.csv"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "minimax-m2.1:cloud"

app = Flask(__name__)

# Global cache so TF-IDF indexing happens once at startup.
MOVIES_DF: Optional[pd.DataFrame] = None
VECTORIZER: Optional[TfidfVectorizer] = None
TFIDF_MATRIX = None
LOAD_ERROR: Optional[str] = None


def load_movies() -> Tuple[pd.DataFrame, TfidfVectorizer]:
    """Load, clean, and index movies metadata using TF-IDF."""
    df = pd.read_csv(CSV_URL, low_memory=False)
    columns = ["title", "overview", "genres", "release_date", "vote_average"]
    df = df[columns].copy()

    # Keep only rows with non-empty overviews.
    df["overview"] = df["overview"].fillna("").astype(str).str.strip()
    df = df[df["overview"] != ""].copy()

    # Ensure remaining columns are clean strings for context and indexing.
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["genres"] = df["genres"].fillna("").astype(str).str.strip()
    df["release_date"] = df["release_date"].fillna("").astype(str).str.strip()
    df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce")

    # Build combined text used for retrieval.
    df["combined_text"] = (
        df["title"] + " " + df["overview"] + " " + df["genres"]
    ).str.strip()

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(df["combined_text"])

    global TFIDF_MATRIX
    TFIDF_MATRIX = matrix
    return df, vectorizer


def retrieve_movies(question: str, top_k: int = 5) -> pd.DataFrame:
    """Retrieve top-k most relevant movies for the user question."""
    if MOVIES_DF is None or VECTORIZER is None or TFIDF_MATRIX is None:
        return pd.DataFrame()

    question_vec = VECTORIZER.transform([question])
    similarities = cosine_similarity(question_vec, TFIDF_MATRIX).flatten()

    top_indices = similarities.argsort()[::-1][:top_k]
    rows = MOVIES_DF.iloc[top_indices].copy()
    rows["similarity_score"] = similarities[top_indices]
    return rows


def build_context(rows: pd.DataFrame) -> str:
    """Format retrieved rows into a single text context block."""
    if rows.empty:
        return "No movie context was retrieved."

    context_parts = []
    for idx, row in enumerate(rows.itertuples(index=False), start=1):
        vote_average = (
            "N/A" if pd.isna(row.vote_average) else f"{float(row.vote_average):.1f}"
        )
        entry = (
            f"Movie {idx}\n"
            f"Title: {row.title}\n"
            f"Overview: {row.overview}\n"
            f"Genres: {row.genres}\n"
            f"Release Date: {row.release_date}\n"
            f"Vote Average: {vote_average}\n"
            f"Score: {row.similarity_score:.4f}"
        )
        context_parts.append(entry)

    return "\n\n".join(context_parts)


def ask_ollama(question: str, context: str) -> str:
    """Generate an answer using Ollama, grounded only in retrieved context."""
    prompt = (
        "You are a movie assistant. Answer the user's question using ONLY the "
        "movie data provided below. If the context does not contain enough "
        "information, say so clearly. Do not invent or assume any facts.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    )

    payload = {"model": OLLAMA_MODEL, "prompt": prompt, "stream": False}

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        answer_text = data.get("response", "").strip()
        if not answer_text:
            return "Ollama returned an empty response."
        return answer_text
    except requests.exceptions.RequestException as exc:
        return (
            "Could not reach Ollama at http://localhost:11434. "
            f"Please make sure Ollama is running with model '{OLLAMA_MODEL}'. "
            f"Details: {exc}"
        )
    except ValueError:
        return "Received an invalid JSON response from Ollama."


@app.route("/", methods=["GET", "POST"])
def index():
    question = ""
    answer = ""
    retrieved_movies = []
    error = None

    if LOAD_ERROR:
        error = LOAD_ERROR
        return render_template(
            "index.html",
            question=question,
            answer=answer,
            rows=retrieved_movies,
            error=error,
        )

    if request.method == "POST":
        question = request.form.get("question", "").strip()

        if not question:
            error = "Please enter a movie-related question before submitting."
        else:
            try:
                retrieved_df = retrieve_movies(question, top_k=5)
                if retrieved_df.empty:
                    error = "No movies were retrieved. Please try a different query."
                else:
                    context = build_context(retrieved_df)
                    answer = ask_ollama(question, context)
                    retrieved_movies = retrieved_df.to_dict(orient="records")
            except Exception as exc:  # Defensive catch to prevent request crashes.
                error = f"An unexpected error occurred while processing your request: {exc}"

    return render_template(
        "index.html",
        question=question,
        answer=answer,
        rows=retrieved_movies,
        error=error,
    )


try:
    MOVIES_DF, VECTORIZER = load_movies()
except Exception as exc:
    LOAD_ERROR = (
        "Failed to load movie metadata from the CSV source. "
        f"Please check your network connection and try again. Details: {exc}"
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5005, debug=False)
