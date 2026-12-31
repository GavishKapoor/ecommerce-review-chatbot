# E-commerce Customer Satisfaction and Review Chatbot

An analysis of 99,441 orders from the Olist dataset, and a RAG chatbot that answers questions about customer reviews.

**Built with:** Python, Pandas, Scikit-learn, Hugging Face, ChromaDB, Gemini, Flask

## Structure
```
app.py                       Flask routes
chatbot/client.py            Gemini connection
chatbot/retriever.py         Embeddings and search (ChromaDB)
chatbot/generator.py         Prompt and Gemini answer
scripts/build_embeddings.py  Makes the review embeddings once
notebooks/                   Analysis, in order 01 to 04
data/                        Review sample and its embeddings
templates/, public/          Web page
tests/                       Tests (no API key needed)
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

If you change the reviews, run `python scripts/build_embeddings.py` again.
The large Olist files are not in Git. The notebooks need them in `data/`.

Run the tests: `pip install -r requirements-dev.txt`, then `pytest`.

## Contributors
- [Gavish Kapoor](https://github.com/GavishKapoor): project idea, first version and development
- Claude Code: restructuring, tests and code improvements
