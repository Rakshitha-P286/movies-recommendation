import streamlit as st
import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------
# Page Configuration
# ---------------------------------

st.set_page_config(
    page_title="MovieMate",
    page_icon="🎬",
    layout="wide"
)

# ---------------------------------
# Load Dataset
# ---------------------------------

@st.cache_data
def load_movies():
    return pd.read_csv("data/movie_tags.csv")


movies = load_movies()

# ---------------------------------
# Load Embedding Model
# ---------------------------------

@st.cache_resource
def load_model():
    return SentenceTransformer(
        "all-MiniLM-L6-v2"
    )


model = load_model()

# ---------------------------------
# Generate Embeddings
# ---------------------------------

@st.cache_resource
def load_embeddings():
    return np.load(
        "data/movie_embeddings.npy"
    )

embeddings = load_embeddings()

# ---------------------------------
# Recommendation Function
# ---------------------------------

def recommend(movie_name, top_n=5):

    movie_index = movies[
        movies["title"] == movie_name
    ].index[0]

    similarity_scores = cosine_similarity(
        [embeddings[movie_index]],
        embeddings
    )[0]

    top_indices = np.argsort(
        similarity_scores
    )[::-1][1:top_n + 1]

    return movies.iloc[top_indices]


# ---------------------------------
# Sidebar
# ---------------------------------

st.sidebar.title("🎬 MovieMate")

st.sidebar.write(
    "Discover movies similar to the ones you love."
)

st.sidebar.markdown("---")

st.sidebar.write(
    "Choose a movie and get personalized recommendations."
)

# ---------------------------------
# Main UI
# ---------------------------------

st.title("🍿 MovieMate")

st.markdown(
    """
    Find your next favorite movie in seconds.
    """
)

movie_list = sorted(
    movies["title"].dropna().unique()
)

selected_movie = st.selectbox(
    "Choose a movie",
    movie_list
)

if st.button("Get Recommendations"):

    recommendations = recommend(
        selected_movie
    )

    st.markdown("---")

    st.subheader(
        f"Because you liked '{selected_movie}'"
    )

    cols = st.columns(5)

    for idx, (_, row) in enumerate(
        recommendations.iterrows()
    ):

        with cols[idx]:

            st.markdown(
                f"""
                ### 🎥

                **{row['title']}**
                """
            )

st.markdown("---")

st.caption(
    "Made for movie lovers 🍿"
)