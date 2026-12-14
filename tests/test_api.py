from fastapi.testclient import TestClient

from music_support.agent.builder import build_support_agent
from music_support.api.app import create_app
from tests.fakes import scripted


def client_with(*replies) -> TestClient:
    return TestClient(create_app(agent_factory=lambda: build_support_agent(scripted(*replies))))


def test_chat_returns_agent_reply():
    with client_with("Hello! How can I help?") as client:
        response = client.post("/api/chat", json={"message": "hi"})
    assert response.status_code == 200
    assert response.json() == {"reply": "Hello! How can I help?"}


def test_chat_rejects_empty_message():
    with client_with() as client:
        assert client.post("/api/chat", json={"message": ""}).status_code == 422


def test_index_serves_chat_page():
    with client_with() as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "Chinook Music" in response.text
