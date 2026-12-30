"""Flask routes for the review chatbot. No RAG logic here: see chatbot/."""

import os

from flask import Flask, jsonify, render_template, request

from chatbot.generator import ask_rag_chatbot, get_client
from chatbot.retriever import get_collection

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    question = request.json.get("message")
    if not question:
        return jsonify({"error": "The question is empty."}), 400
    return jsonify({"response": ask_rag_chatbot(question)})


if __name__ == "__main__":
    # Check the key and build the vector database before the first visitor comes.
    get_client()
    get_collection()
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
