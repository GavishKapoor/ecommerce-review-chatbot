"""Make the review embeddings once. Run: python scripts/build_embeddings.py

Run it again only if data/reviews_sample.csv or the embedding model changes.
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from google.genai import errors  # noqa: E402

from chatbot.retriever import EMBEDDINGS_PATH, embed, load_reviews  # noqa: E402

BATCH_SIZE = 50
MAX_TRIES = 5


def embed_batch(batch):
    """Return the embeddings of one batch. Wait one minute at the free limit."""
    for _ in range(MAX_TRIES):
        try:
            return embed(batch, "RETRIEVAL_DOCUMENT")
        except errors.ClientError as error:
            if error.code != 429:
                raise
            print("Free limit reached. Waiting one minute...")
            time.sleep(60)
    raise SystemExit("The daily free limit is probably used. Try again tomorrow.")


def main():
    reviews = load_reviews()
    embeddings = []
    for start in range(0, len(reviews), BATCH_SIZE):
        embeddings += embed_batch(reviews[start : start + BATCH_SIZE])
        print(f"{len(embeddings)} of {len(reviews)} reviews done")
    if len(embeddings) != len(reviews):
        raise SystemExit("Gemini returned the wrong number of embeddings.")
    np.save(EMBEDDINGS_PATH, np.array(embeddings, dtype=np.float32))
    print(f"Saved: {EMBEDDINGS_PATH}")


if __name__ == "__main__":
    main()
