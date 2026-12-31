"""Tests for app.py. The chatbot is replaced, so no API key is needed."""

import pytest

import app as app_module


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "ask_rag_chatbot", lambda q: f"Answer to: {q}")
    return app_module.app.test_client()


def test_home_page_loads_with_its_css_and_js(client):
    page = client.get("/")
    assert page.status_code == 200
    assert b"css/style.css" in page.data and b"js/main.js" in page.data


@pytest.mark.parametrize("path", ["css/style.css", "js/main.js"])
def test_static_files_exist(client, path):
    assert client.get(f"/static/{path}").status_code == 200


def test_chat_returns_the_answer(client):
    reply = client.post("/chat", json={"message": "delivery?"})
    assert reply.get_json() == {"response": "Answer to: delivery?"}


def test_chat_refuses_an_empty_question(client):
    assert client.post("/chat", json={"message": ""}).status_code == 400


def test_chat_refuses_a_very_long_question(client):
    assert client.post("/chat", json={"message": "a" * 501}).status_code == 400


def test_chat_hides_the_details_of_an_error(client, monkeypatch):
    def fail(question):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(app_module, "ask_rag_chatbot", fail)
    reply = client.post("/chat", json={"message": "delivery?"})
    assert reply.status_code == 503 and b"secret" not in reply.data


def test_warmup_loads_the_client_and_the_reviews(client, monkeypatch):
    loaded = []
    monkeypatch.setattr(app_module, "get_client", lambda: loaded.append("client"))
    monkeypatch.setattr(app_module, "get_collection", lambda: loaded.append("reviews"))
    assert client.get("/warmup").status_code == 204
    assert loaded == ["client", "reviews"]
