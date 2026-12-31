"""Flask routes for the review chatbot. No RAG logic here: see chatbot/."""

import os

from flask import Flask, jsonify, render_template, request

from chatbot.client import get_client
from chatbot.generator import ask_rag_chatbot
from chatbot.retriever import get_collection

# Vercel serves public/ directly, so /static/... works there and on your PC.
app = Flask(__name__, static_folder="public/static")

MAX_QUESTION_LENGTH = 500


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/warmup")
def warmup():
    """Load ChromaDB while the visitor reads the page. The first load is slow."""
    get_client()
    get_collection()
    return "", 204


@app.route("/chat", methods=["POST"])
def chat():
    question = (request.get_json(silent=True) or {}).get("message")
    if not isinstance(question, str) or not question.strip():
        return jsonify({"error": "The question is empty."}), 400
    if len(question) > MAX_QUESTION_LENGTH:
        return jsonify({"error": "The question is too long."}), 400
    try:
        return jsonify({"response": ask_rag_chatbot(question)})
    except Exception:
        app.logger.exception("The chatbot failed")  # details are only in the logs
        return jsonify({"error": "The chatbot is busy. Try again in one minute."}), 503


if __name__ == "__main__":
    # Check the key and build the vector database before the first visitor comes.
    get_client()
    get_collection()
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
