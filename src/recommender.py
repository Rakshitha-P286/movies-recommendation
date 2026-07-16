import pandas as pd
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------------
# Load cleaned dataset
# -----------------------------
data_path = Path(__file__).resolve().parent.parent / "data" / "clean_movies.csv"

movies = pd.read_csv(data_path)

print("Creating TF-IDF vectors...")

# -----------------------------
# Convert movie overviews into vectors
# -----------------------------
tfidf = TfidfVectorizer(
    stop_words="english"
)

tfidf_matrix = tfidf.fit_transform(
    movies["overview"]
)

print("Calculating cosine similarity...")

# -----------------------------
# Similarity matrix
# -----------------------------
similarity_matrix = cosine_similarity(
    tfidf_matrix,
    tfidf_matrix
)

# -----------------------------
# Create title-index mapping
# -----------------------------
indices = pd.Series(
    movies.index,
    index=movies["title"]
).drop_duplicates()


# -----------------------------
# Recommendation Function
# -----------------------------
def recommend(movie_title, top_n=5):

    if movie_title not in indices:
        return f"Movie '{movie_title}' not found in dataset."

    movie_index = indices[movie_title]

    similarity_scores = list(
        enumerate(similarity_matrix[movie_index])
    )

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    similarity_scores = similarity_scores[1:top_n + 1]

    movie_indices = [
        score[0]
        for score in similarity_scores
    ]

    recommendations = movies["title"].iloc[movie_indices]

    return recommendations


# -----------------------------
# Main Program
# -----------------------------
if __name__ == "__main__":

    print("\n===== Movie Recommendation System =====\n")

    movie_name = input(
        "Enter a movie name: "
    )

    results = recommend(movie_name)

    print("\nRecommended Movies:\n")

    print(results)