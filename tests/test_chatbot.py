"""Tests for chatbot/. Fake models are used, so nothing is downloaded."""

from types import SimpleNamespace

import numpy as np
import pytest

from chatbot import generator, retriever


def test_sample_has_500_reviews():
    assert len(retriever.load_reviews()) == 500


def test_search_returns_the_nearest_review(monkeypatch):
    pytest.importorskip("chromadb")
    vectors = {"late delivery": [1.0, 0.0], "great toy": [0.0, 1.0], "slow": [0.9, 0.1]}
    model = SimpleNamespace(encode=lambda texts: np.array([vectors[t] for t in texts]))
    monkeypatch.setattr(retriever, "get_embedding_model", lambda: model)
    monkeypatch.setattr(retriever, "load_reviews", lambda: ["late delivery", "great toy"])
    retriever.get_collection.cache_clear()
    assert retriever.search_relevant_reviews("slow", n_results=1) == ["late delivery"]
    retriever.get_collection.cache_clear()


def test_prompt_contains_reviews_and_question():
    prompt = generator.build_prompt("Is delivery late?", ["Chegou tarde"])
    assert "- Chegou tarde" in prompt and "Is delivery late?" in prompt


def test_pipeline_sends_found_reviews_to_gemini(monkeypatch):
    sent = {}

    def generate_content(model, contents):
        sent["contents"] = contents
        return SimpleNamespace(text="Insight")

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    monkeypatch.setattr(generator, "get_client", lambda: client)
    monkeypatch.setattr(generator, "search_relevant_reviews", lambda q, n_results: ["R1"])
    assert generator.ask_rag_chatbot("Q") == "Insight"
    assert "- R1" in sent["contents"]


def test_missing_key_gives_a_clear_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    generator.get_client.cache_clear()
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        generator.get_client()
