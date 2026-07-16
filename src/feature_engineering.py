import pandas as pd
import ast

# ==========================
# Load datasets
# ==========================

movies = pd.read_csv(
    "data/movies_metadata.csv",
    low_memory=False
)

credits = pd.read_csv(
    "data/credits.csv"
)

keywords = pd.read_csv(
    "data/keywords.csv"
)

print("Movies Shape:", movies.shape)
print("Credits Shape:", credits.shape)
print("Keywords Shape:", keywords.shape)

# ==========================
# Select useful columns
# ==========================

movies = movies[
    [
        "id",
        "title",
        "overview",
        "genres"
    ]
]

# ==========================
# Clean movie IDs
# ==========================

movies = movies.dropna(subset=["id"])

movies["id"] = pd.to_numeric(
    movies["id"],
    errors="coerce"
)

movies = movies.dropna(subset=["id"])

movies["id"] = movies["id"].astype(int)

# ==========================
# Merge datasets
# ==========================

movies = movies.merge(
    credits,
    on="id"
)

movies = movies.merge(
    keywords,
    on="id"
)

print("After Merge:", movies.shape)

# ==========================
# Extract Director
# ==========================

def get_director(text):

    try:
        crew = ast.literal_eval(text)

        for member in crew:
            if member["job"] == "Director":
                return member["name"]

    except:
        pass

    return ""

movies["director"] = movies["crew"].apply(
    get_director
)

# ==========================
# Extract Top 3 Cast Members
# ==========================

def get_cast(text):

    try:
        cast = ast.literal_eval(text)

        names = []

        for actor in cast[:3]:
            names.append(actor["name"])

        return names

    except:
        return []

movies["cast"] = movies["cast"].apply(
    get_cast
)

# ==========================
# Extract Keywords
# ==========================

def get_keywords(text):

    try:
        keywords = ast.literal_eval(text)

        return [
            item["name"]
            for item in keywords
        ]

    except:
        return []

movies["keywords"] = movies["keywords"].apply(
    get_keywords
)

# ==========================
# Extract Genres
# ==========================

def get_genres(text):

    try:
        genres = ast.literal_eval(text)

        return [
            item["name"]
            for item in genres
        ]

    except:
        return []

movies["genres"] = movies["genres"].apply(
    get_genres
)

# ==========================
# Fill missing overviews
# ==========================

movies["overview"] = movies[
    "overview"
].fillna("")

# ==========================
# Create Tags Column
# ==========================

movies["tags"] = (
    movies["overview"]
    + " "
    + movies["genres"].astype(str)
    + " "
    + movies["keywords"].astype(str)
    + " "
    + movies["cast"].astype(str)
    + " "
    + movies["director"].astype(str)
)

# ==========================
# Save final dataset
# ==========================

movies[
    ["title", "tags"]
].to_csv(
    "data/movie_tags.csv",
    index=False
)

print("\nmovie_tags.csv created successfully!\n")

print(
    movies[
        ["title", "tags"]
    ].head()
)