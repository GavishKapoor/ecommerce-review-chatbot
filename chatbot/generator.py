"""Generation: send the reviews and the question to Gemini and return its answer."""

from chatbot.client import get_client
from chatbot.retriever import search_relevant_reviews

MODEL_NAME = "gemini-3.6-flash"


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
Write short, plain text. Do not use Markdown, asterisks or headings.
"""


def ask_rag_chatbot(question):
    """Run the full RAG pipeline: retrieve the reviews, then generate the answer."""
    reviews = search_relevant_reviews(question, n_results=5)
    response = get_client().models.generate_content(
        model=MODEL_NAME, contents=build_prompt(question, reviews)
    )
    return response.text
