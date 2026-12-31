"""Tests for chatbot/. Fake models are used, so nothing is downloaded."""

from types import SimpleNamespace

import numpy as np
import pytest

from chatbot import client, generator, retriever


def test_sample_has_500_reviews():
    assert len(retriever.load_reviews()) == 500


@pytest.fixture
def small_store(monkeypatch, tmp_path):
    """Two reviews with simple embeddings: x is delivery, y is the product."""
    path = tmp_path / "embeddings.npy"
    np.save(path, np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    monkeypatch.setattr(retriever, "EMBEDDINGS_PATH", str(path))
    monkeypatch.setattr(retriever, "load_reviews", lambda: ["late delivery", "great toy"])
    retriever.get_collection.cache_clear()
    yield
    retriever.get_collection.cache_clear()


def test_search_returns_the_nearest_review(small_store, monkeypatch):
    monkeypatch.setattr(retriever, "embed", lambda texts, task_type: [[0.9, 0.1]])
    assert retriever.search_relevant_reviews("slow", n_results=1) == ["late delivery"]


def test_old_embeddings_give_a_clear_error(small_store, monkeypatch):
    monkeypatch.setattr(retriever, "load_reviews", lambda: ["only one review"])
    with pytest.raises(ValueError, match="build_embeddings"):
        retriever.get_collection()


def test_embed_returns_one_embedding_for_each_text(monkeypatch):
    def embed_content(model, contents, config):
        assert config["task_type"] == "RETRIEVAL_QUERY"
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0]) for _ in contents])

    fake = SimpleNamespace(models=SimpleNamespace(embed_content=embed_content))
    monkeypatch.setattr(retriever, "get_client", lambda: fake)
    assert retriever.embed(["a", "b"], "RETRIEVAL_QUERY") == [[1.0], [1.0]]


def test_prompt_contains_reviews_and_question():
    prompt = generator.build_prompt("Is delivery late?", ["Chegou tarde"])
    assert "- Chegou tarde" in prompt and "Is delivery late?" in prompt


def test_pipeline_sends_found_reviews_to_gemini(monkeypatch):
    sent = {}

    def generate_content(model, contents):
        sent["contents"] = contents
        return SimpleNamespace(text="Insight")

    fake = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    monkeypatch.setattr(generator, "get_client", lambda: fake)
    monkeypatch.setattr(generator, "search_relevant_reviews", lambda q, n_results: ["R1"])
    assert generator.ask_rag_chatbot("Q") == "Insight"
    assert "- R1" in sent["contents"]


def test_missing_key_gives_a_clear_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client.get_client.cache_clear()
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        client.get_client()
