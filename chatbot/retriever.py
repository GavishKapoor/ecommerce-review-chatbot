"""Retrieval: find the reviews that are nearest in meaning to a question.

The review embeddings are made once by scripts/build_embeddings.py and saved in
data/. The app only makes an embedding for each question, so it stays small.
"""

import csv
import os
from functools import lru_cache

import numpy as np

from chatbot.client import get_client

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REVIEWS_PATH = os.path.join(BASE_DIR, "data", "reviews_sample.csv")
EMBEDDINGS_PATH = os.path.join(BASE_DIR, "data", "review_embeddings.npy")

EMBEDDING_MODEL = "gemini-embedding-001"
DIMENSIONS = 768


def load_reviews():
    """Return the text of the sample reviews as a list."""
    with open(REVIEWS_PATH, encoding="utf-8", newline="") as file:
        return [row["review_comment_message"] for row in csv.DictReader(file)]


def embed(texts, task_type):
    """Return one embedding for each text.

    task_type is RETRIEVAL_DOCUMENT for reviews and RETRIEVAL_QUERY for questions.
    """
    result = get_client().models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config={"task_type": task_type, "output_dimensionality": DIMENSIONS},
    )
    return [embedding.values for embedding in result.embeddings]


@lru_cache(maxsize=1)
def get_collection():
    """Create the ChromaDB collection once and store all review embeddings in it."""
    import chromadb

    reviews = load_reviews()
    embeddings = np.load(EMBEDDINGS_PATH)
    if len(embeddings) != len(reviews):
        raise ValueError("Run scripts/build_embeddings.py again: the reviews changed.")
    collection = chromadb.EphemeralClient().get_or_create_collection(
        name="ecommerce_reviews",
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )
    collection.upsert(
        embeddings=embeddings.tolist(),
        documents=reviews,
        ids=[str(i) for i in range(len(reviews))],
    )
    return collection


def search_relevant_reviews(query, n_results=5):
    """Return the reviews that are nearest in meaning to the query."""
    results = get_collection().query(
        query_embeddings=embed([query], "RETRIEVAL_QUERY"), n_results=n_results
    )
    return results["documents"][0]
