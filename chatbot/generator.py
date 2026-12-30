"""Generation: send the reviews and the question to Gemini and return its answer."""

import os
from functools import lru_cache

from dotenv import load_dotenv

from chatbot.retriever import search_relevant_reviews

load_dotenv()

MODEL_NAME = "gemini-3.6-flash"


@lru_cache(maxsize=1)
def get_client():
    """Create the Gemini client once. Raise ValueError if the key is missing."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing. Add it to the .env file.")
    from google import genai

    return genai.Client(api_key=api_key)


def build_prompt(question, reviews):
    """Return the prompt: the role, the reviews and the question."""
    context = "\n".join(f"- {review}" for review in reviews)
    return f"""You are an e-commerce customer feedback analyst.
Answer the user's question in English. Use only the customer reviews below,
which are in Portuguese.

Customer Reviews:
{context}

Question: {question}

Give a summary or insight from these reviews that is relevant to the question.
"""


def ask_rag_chatbot(question):
    """Run the full RAG pipeline: retrieve the reviews, then generate the answer."""
    reviews = search_relevant_reviews(question, n_results=5)
    response = get_client().models.generate_content(
        model=MODEL_NAME, contents=build_prompt(question, reviews)
    )
    return response.text
