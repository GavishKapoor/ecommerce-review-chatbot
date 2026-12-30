"""Retrieval: load the reviews, turn them into embeddings and search them."""

import os
from functools import lru_cache

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REVIEWS_PATH = os.path.join(BASE_DIR, "data", "reviews_sample.csv")
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def load_reviews():
    """Return the text of the sample reviews as a list."""
    return pd.read_csv(REVIEWS_PATH)["review_comment_message"].tolist()


@lru_cache(maxsize=1)
def get_embedding_model():
    """Load the embedding model once. The import is slow, so it is done here."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_collection():
    """Create the ChromaDB collection once and store all review embeddings in it."""
    import chromadb

    reviews = load_reviews()
    embeddings = get_embedding_model().encode(reviews)
    collection = chromadb.Client().create_collection(name="ecommerce_reviews")
    collection.add(
        embeddings=embeddings.tolist(),
        documents=reviews,
        ids=[str(i) for i in range(len(reviews))],
    )
    return collection


def search_relevant_reviews(query, n_results=5):
    """Return the reviews that are nearest in meaning to the query."""
    query_embedding = get_embedding_model().encode([query]).tolist()
    results = get_collection().query(
        query_embeddings=query_embedding, n_results=n_results
    )
    return results["documents"][0]
