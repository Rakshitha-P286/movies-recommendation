import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================
# Load Dataset
# ==========================

movies = pd.read_csv(
    "data/movie_tags.csv"
)

print("Movies Loaded:", len(movies))

# ==========================
# Load Embedding Model
# ==========================

print("Loading Model...")

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# ==========================
# Create Embeddings
# ==========================

print("Creating Embeddings...")

embeddings = model.encode(
    movies["tags"].tolist(),
    show_progress_bar=True
)

# ==========================
# Recommendation Function
# ==========================

def recommend(movie_name, top_n=5):

    if movie_name not in movies["title"].values:
        return "Movie not found."

    movie_index = movies[
        movies["title"] == movie_name
    ].index[0]

    similarity_scores = cosine_similarity(
        [embeddings[movie_index]],
        embeddings
    )[0]

    top_indices = np.argsort(
        similarity_scores
    )[::-1][1:top_n+1]

    return movies.iloc[
        top_indices
    ][["title"]]

# ==========================
# Main Loop
# ==========================

while True:

    movie = input(
        "\nEnter Movie Name (or exit): "
    )

    if movie.lower() == "exit":
        break

    print(
        recommend(movie)
    )