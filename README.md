# MovieMate — Movie Recommendation System

MovieMate is a content-based movie recommendation project with a Streamlit interface. It recommends titles similar to a selected movie using precomputed text embeddings and cosine similarity.

The repository also contains separate TF-IDF-based recommendation scripts and data-preparation scripts for building movie tags from metadata, credits, and keywords.

## Current implementation

### Streamlit application

The root `app.py`:
- Loads the movie table from `data/movie_tags.csv`.
- Loads the Sentence Transformers model `all-MiniLM-L6-v2`.
- Loads precomputed vectors from `data/movie_embeddings.npy`.
- Finds the selected movie's vector and ranks other movies by cosine similarity.
- Displays the top five recommended titles in the Streamlit interface.

### Alternative recommendation scripts

- `src/recommender.py`: TF-IDF vectorization over movie overviews.
- `src/hybrid_recommender.py`: TF-IDF over prepared movie tags.
- `src/embedding_recommender.py`: generates sentence embeddings at runtime and recommends by cosine similarity.
- `src/preprocessing.py`: creates a cleaned movie-title/overview dataset.
- `src/feature_engineering.py`: merges movie metadata, credits, and keyword data, then extracts genres, cast, director, and keywords into a text field.
- `src/generate_embeddings.py`: generates and saves embeddings for the tag dataset.

These are alternative experimentation paths; the Streamlit UI currently uses the precomputed embedding path in `app.py`.

## Technology

- Python
- Streamlit
- pandas and NumPy
- scikit-learn (TF-IDF and cosine similarity)
- Sentence Transformers (`all-MiniLM-L6-v2`)
- PyTorch (model runtime)

## Repository structure

```text
.
├── app.py
├── requirements.txt
├── data/
│   ├── clean_movies.csv
│   ├── movie_tags.csv
│   └── movie_embeddings.npy
├── notebooks/
│   └── EDA.ipynb
└── src/
    ├── preprocessing.py
    ├── feature_engineering.py
    ├── recommender.py
    ├── hybrid_recommender.py
    ├── embedding_recommender.py
    └── generate_embeddings.py
```

## Run locally

Prerequisites: Python and pip. A working PyTorch installation is required by Sentence Transformers.

1. Clone the repository:

   ```bash
   git clone https://github.com/Rakshitha-P286/movies-recommendation.git
   cd movies-recommendation
   ```

2. Create and activate a virtual environment:

   **Windows PowerShell**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the Streamlit application:

   ```bash
   python -m streamlit run app.py
   ```

Streamlit prints the local URL (normally `http://localhost:8501`).

The first run may download the `all-MiniLM-L6-v2` model if it is not already cached.

## Rebuilding the data artifacts

The preprocessing and feature-engineering scripts expect source metadata files such as `movies_metadata.csv`, `credits.csv`, and `keywords.csv` under `data/`. Those raw input files are not included in the current repository tree.

If you have the appropriate source datasets, the intended preparation sequence is:
1. Run `src/preprocessing.py` to create `data/clean_movies.csv`.
2. Run `src/feature_engineering.py` to create `data/movie_tags.csv` (requires the metadata, credits, and keywords input files).
3. Run `src/generate_embeddings.py` to create `data/movie_embeddings.npy`.

The current Streamlit app expects the prepared `movie_tags.csv` and `movie_embeddings.npy` files to exist.

## How recommendations work

For the selected movie, the application retrieves its stored embedding, calculates cosine similarity against the embedding matrix, sorts the scores, excludes the selected item at the top of the sorted list, and returns the next five titles.

This is content-based similarity, not collaborative filtering. It does not learn from user ratings, watch history, or preferences across users.

## Limitations

- Similarity depends on the quality and coverage of the movie tags and embedding artifacts.
- The current UI displays titles only; it does not show posters, synopsis, release year, or similarity scores.
- The Streamlit recommendation function expects an exact title match in the loaded dataset.
- Recommendation quality has not been independently evaluated in the repository.
- The raw source datasets needed to regenerate all artifacts are not included in the current tree.

## Contributing

Issues and pull requests are welcome. Include a reproducible example and explain how recommendation quality or data handling changes. Respect the terms and licensing of any movie metadata datasets used.

## License

No license file was present in the repository when this README was updated. Unless a license is added, standard copyright applies and reuse permissions are not explicitly granted.
