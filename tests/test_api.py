import fakeredis
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from music_support.agent.builder import build_support_agent
from music_support.agent.classifier import build_classifier
from music_support.api.app import create_app
from tests.fakes import scripted, tool_call

TRIAGE = {"category": "billing", "urgency": "high", "sentiment": "angry", "summary": "Charged twice."}


def client_with(*replies, triage: dict | None = TRIAGE) -> TestClient:
    triages = [tool_call("TicketClassification", triage) if triage else "not a tool call"] * 10
    return TestClient(
        create_app(
            agent_factory=lambda: build_support_agent(scripted(*replies), checkpointer=InMemorySaver()),
            redis_factory=lambda: fakeredis.aioredis.FakeRedis(decode_responses=True),
            classifier_factory=lambda: build_classifier(scripted(*triages)),
            use_database=False,
        )
    )


def test_chat_returns_agent_reply():
    with client_with("Hello! How can I help?") as client:
        response = client.post("/api/chat", json={"message": "hi"})
    assert response.status_code == 200
    body = response.json()
    assert body["reply"] == "Hello! How can I help?" and body["ticket"] == TRIAGE
    assert body["thread_id"]


def test_chat_still_answers_when_triage_fails():
    with client_with("Sure.", triage=None) as client:
        response = client.post("/api/chat", json={"message": "hi"})
    assert response.status_code == 200
    assert response.json()["ticket"] is None


def test_chat_rejects_empty_message():
    with client_with() as client:
        assert client.post("/api/chat", json={"message": ""}).status_code == 422


def test_index_serves_chat_page():
    with client_with() as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "Chinook Music" in response.text


def test_chat_is_rate_limited(settings_env):
    settings_env(RATE_LIMIT_PER_MINUTE="2")
    with client_with("one", "two", "three") as client:
        assert client.post("/api/chat", json={"message": "a"}).status_code == 200
        assert client.post("/api/chat", json={"message": "b"}).status_code == 200
        blocked = client.post("/api/chat", json={"message": "c"})
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) > 0


def test_thread_keeps_conversation_history():
    with client_with("Nice to meet you, Ana.", "Your name is Ana.") as client:
        first = client.post("/api/chat", json={"message": "I'm Ana"}).json()
        thread = first["thread_id"]
        second = client.post("/api/chat", json={"message": "What's my name?", "thread_id": thread}).json()
        assert second["thread_id"] == thread
        history = client.get(f"/api/chat/{thread}/history").json()
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]
    assert history[-1]["text"] == "Your name is Ana."


def test_new_chat_starts_empty():
    with client_with("Hi") as client:
        assert client.get("/api/chat/unknown-thread/history").json() == []
