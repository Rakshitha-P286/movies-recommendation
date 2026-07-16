import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer

print("Loading dataset...")

movies = pd.read_csv(
    "data/movie_tags.csv"
)

print("Loading model...")

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Generating embeddings...")

embeddings = model.encode(
    movies["tags"].tolist(),
    show_progress_bar=True
)

np.save(
    "data/movie_embeddings.npy",
    embeddings
)

print("Embeddings saved successfully!")