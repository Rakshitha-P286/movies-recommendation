import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================
# Load Data
# ==========================

movies = pd.read_csv(
    "data/movie_tags.csv"
)

print("Dataset Loaded Successfully")
print("Movies:", len(movies))

# ==========================
# TF-IDF Vectorization
# ==========================

print("Creating TF-IDF Matrix...")

tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

tfidf_matrix = tfidf.fit_transform(
    movies["tags"]
)

# ==========================
# Similarity Matrix
# ==========================

print("Calculating Similarity Matrix...")

similarity = cosine_similarity(
    tfidf_matrix,
    tfidf_matrix
)

# ==========================
# Index Mapping
# ==========================

indices = pd.Series(
    movies.index,
    index=movies["title"]
).drop_duplicates()

# ==========================
# Recommendation Function
# ==========================

def recommend(movie_name, top_n=5):

    if movie_name not in indices:
        return f"Movie '{movie_name}' not found"

    idx = indices[movie_name]

    scores = list(
        enumerate(similarity[idx])
    )

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    scores = scores[1:top_n + 1]

    movie_indices = [
        i[0]
        for i in scores
    ]

    return movies["title"].iloc[
        movie_indices
    ]

# ==========================
# Main Program
# ==========================

while True:

    movie = input(
        "\nEnter Movie Name (or exit): "
    )

    if movie.lower() == "exit":
        break

    print("\nRecommendations:\n")

    print(
        recommend(movie)
    )