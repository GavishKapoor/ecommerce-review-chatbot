---
title: Ecommerce Review Chatbot
emoji: 🛒
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 8080
pinned: false
---

# E-commerce Customer Satisfaction and Review Chatbot

An analysis of 99,441 orders from the Olist dataset, and a RAG chatbot that answers questions about customer reviews.

**Built with:** Python, Pandas, Scikit-learn, Hugging Face, sentence-transformers, ChromaDB, Gemini, Flask

## Structure
```
app.py                  Flask routes
chatbot/retriever.py    Embeddings and search (ChromaDB)
chatbot/generator.py    Prompt and Gemini answer
notebooks/              Analysis, in order 01 to 04
data/                   Review sample. Large Olist files stay on your PC.
templates/, static/     Web page
tests/                  Tests (no API key needed)
```

## Results
| Model | Accuracy | Recall, unhappy customers |
|---|---|---|
| Logistic regression | 79% | 14% |
| Logistic regression, balanced classes | 66% | 47% |

## Run
1. `pip install -r requirements.txt`
2. Create a `.env` file with `GEMINI_API_KEY=your_key`
3. `python app.py`, then open http://localhost:5000

Run the tests: `pip install -r requirements-dev.txt`, then `pytest`.

## Contributors
- [Gavish Kapoor](https://github.com/GavishKapoor): project idea, first version and development
- Claude Code: restructuring, tests and code improvements
