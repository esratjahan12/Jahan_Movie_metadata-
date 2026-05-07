# Jahan_Movie_metadata

`Jahan_Movie_metadata` is a Flask Retrieval Augmented Generation (RAG) web app for movie Q&A.  
It retrieves relevant movies from a metadata dataset using TF-IDF + cosine similarity, then asks an Ollama model to answer strictly from the retrieved context.

## Setup

1. Open a terminal in the project folder:
   - `cd Jahan_Movie_metadata`
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Ensure Ollama is installed and running locally.
4. Make sure model `minimax-m2.1:cloud` is available in Ollama.

## Run

1. Start the Flask app:
   - `python app.py`
2. Open:
   - `http://127.0.0.1:5005`

## Sample Question

- `Find movies about space travel and exploration.`

## Notes

- The app must run with Ollama available at `http://localhost:11434`.
- Required model: `minimax-m2.1:cloud`.
- TF-IDF indexing is built once at startup and reused for each request.
- If CSV loading fails, Ollama is down, or input is empty, the app shows a user-friendly error message in the UI.
