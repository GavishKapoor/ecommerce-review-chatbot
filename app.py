# app.py — RAG Chatbot Web App (E-commerce Reviews)
# ============================================================
# Kaam: Notebook mein jo RAG pipeline banayi thi, usko web interface deta hai
# Startup pe embeddings ek baar banate hain, phir har chat request pe reuse karte hain
# ============================================================

import os
import pandas as pd
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer
import chromadb

# ---- Step 1: Keys load karo ----
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY .env file mein missing hai!")

client = genai.Client(api_key=GEMINI_API_KEY)

# ---- Step 2: Data load karo (app start hote hi ek baar) ----
print("Loading data...")
rag_sample = pd.read_csv("data/reviews_sample.csv")

# ---- Step 3: Embedding model load karo (ek baar) ----
print("Loading embedding model...")
embedding_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

review_texts = rag_sample["review_comment_message"].tolist()
review_embeddings = embedding_model.encode(review_texts, show_progress_bar=True)

# ---- Step 4: ChromaDB setup karo (ek baar) ----
print("Setting up vector database...")
chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="ecommerce_reviews")
collection.add(
    embeddings=review_embeddings.tolist(),
    documents=review_texts,
    ids=[str(i) for i in range(len(review_texts))]
)
print("Setup complete! Ready to chat.")


def search_relevant_reviews(query, n_results=5):
    """User ke sawal se related reviews dhoondhta hai"""
    query_embedding = embedding_model.encode([query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=n_results)
    return results["documents"][0]


def ask_rag_chatbot(user_question):
    """Poora RAG pipeline: retrieval + generation"""
    relevant_reviews = search_relevant_reviews(user_question, n_results=5)
    context = "\n".join([f"- {review}" for review in relevant_reviews])

    prompt = f"""Tum ek e-commerce customer feedback analyst ho.
Neeche diye gaye customer reviews (Portuguese mein) ke basis par,
user ke sawal ka answer English mein do.

Customer Reviews:
{context}

Sawal: {user_question}

In reviews ka summary/insight do, jo sawal se relevant ho.
"""
    response = client.models.generate_content(model="gemini-3.6-flash", contents=prompt)
    return response.text


# ---- Flask App ----
app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    user_question = request.json.get("message")
    if not user_question:
        return jsonify({"error": "Question khaali hai"}), 400

    answer = ask_rag_chatbot(user_question)
    return jsonify({"response": answer})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)