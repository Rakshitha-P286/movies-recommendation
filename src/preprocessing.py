import pandas as pd
from pathlib import Path


def load_data():
    """
    Load movies metadata dataset.
    """
    data_path = Path(__file__).resolve().parent.parent / "data" / "movies_metadata.csv"

    movies = pd.read_csv(
        data_path,
        low_memory=False
    )

    return movies


def clean_data():
    """
    Clean dataset and save cleaned file.
    """

    movies = load_data()

    print(f"Original Dataset Shape: {movies.shape}")

    # Keep only required columns
    movies = movies[["title", "overview"]]

    # Remove missing values
    movies.dropna(inplace=True)

    # Remove duplicates
    movies.drop_duplicates(inplace=True)

    print(f"Cleaned Dataset Shape: {movies.shape}")

    output_path = Path(__file__).resolve().parent.parent / "data" / "clean_movies.csv"

    movies.to_csv(
        output_path,
        index=False
    )

    print(f"\nCleaned dataset saved successfully.")
    print(f"Location: {output_path}")


if __name__ == "__main__":
    clean_data()