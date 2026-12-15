import pytest

from music_support.api.app import create_app
from tests.conftest import needs_postgres
from tests.helpers import TRIAGE, make_app, running

CUSTOMER = {"email": "luisg@embraer.com.br", "account_number": 1}
REP = {"email": "jane@chinookcorp.com", "account_number": 3}


async def test_chat_returns_agent_reply():
    async with running(make_app("Hello! How can I help?")) as client:
        response = await client.post("/api/chat", json={"message": "hi"})
    assert response.status_code == 200
    body = response.json()
    assert body["reply"] == "Hello! How can I help?" and body["ticket"] == TRIAGE
    assert body["thread_id"]


async def test_chat_still_answers_when_triage_fails():
    async with running(make_app("Sure.", triage=None)) as client:
        response = await client.post("/api/chat", json={"message": "hi"})
    assert response.status_code == 200 and response.json()["ticket"] is None


async def test_chat_rejects_empty_message():
    async with running(make_app()) as client:
        assert (await client.post("/api/chat", json={"message": ""})).status_code == 422


async def test_index_serves_chat_page():
    async with running(make_app()) as client:
        response = await client.get("/")
    assert response.status_code == 200 and "Chinook Music" in response.text


async def test_chat_is_rate_limited(settings_env):
    settings_env(RATE_LIMIT_PER_MINUTE="2")
    async with running(make_app("one", "two", "three")) as client:
        assert (await client.post("/api/chat", json={"message": "a"})).status_code == 200
        assert (await client.post("/api/chat", json={"message": "b"})).status_code == 200
        blocked = await client.post("/api/chat", json={"message": "c"})
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) > 0


async def test_thread_keeps_conversation_history():
    async with running(make_app("Nice to meet you, Ana.", "Your name is Ana.")) as client:
        thread = (await client.post("/api/chat", json={"message": "I'm Ana"})).json()["thread_id"]
        second = await client.post("/api/chat", json={"message": "My name?", "thread_id": thread})
        assert second.json()["thread_id"] == thread
        history = (await client.get(f"/api/chat/{thread}/history")).json()
    assert [m["role"] for m in history["messages"]] == ["user", "assistant", "user", "assistant"]
    assert history["messages"][-1]["text"] == "Your name is Ana."
    assert history["status"] == "idle"


async def test_guest_gets_session_cookie():
    async with running(make_app()) as client:
        response = await client.get("/api/auth/me")
    assert response.json() == {"name": "Guest", "role": "guest"}
    cookie = response.headers["set-cookie"].lower()
    assert "session=" in cookie and "httponly" in cookie and "samesite=lax" in cookie


async def test_threads_are_private_to_their_session():
    app = make_app("Secret reply")
    async with running(app) as alice, running(app) as mallory:
        thread = (await alice.post("/api/chat", json={"message": "my secret"})).json()["thread_id"]
        assert len((await alice.get(f"/api/chat/{thread}/history")).json()["messages"]) == 2
        # Same thread id, different session: nothing to see.
        assert (await mallory.get(f"/api/chat/{thread}/history")).json()["messages"] == []


@needs_postgres
async def test_customer_login_and_logout(db_pool):
    async with running(make_app(use_database=True)) as client:
        guest_cookie = (await client.get("/api/auth/me")).cookies.get("session")
        login = await client.post("/api/auth/login", json=CUSTOMER)
        assert login.json() == {"name": "Luís Gonçalves", "role": "customer"}
        assert login.cookies.get("session") != guest_cookie  # token rotated on login
        assert (await client.get("/api/auth/me")).json()["role"] == "customer"

        assert (await client.post("/api/auth/logout")).status_code == 204
        assert (await client.get("/api/auth/me")).json()["role"] == "guest"


@needs_postgres
async def test_rep_login(db_pool):
    async with running(make_app(use_database=True)) as client:
        assert (await client.post("/api/auth/login", json=REP)).json() == {
            "name": "Jane Peacock",
            "role": "rep",
        }


@needs_postgres
async def test_only_support_agents_sign_in_as_reps(db_pool):
    async with running(make_app(use_database=True)) as client:
        manager = {"email": "nancy@chinookcorp.com", "account_number": 2}  # Sales Manager
        assert (await client.post("/api/auth/login", json=manager)).status_code == 401


async def test_sign_in_is_off_without_demo_login(settings_env):
    settings_env(DEMO_LOGIN="false")
    async with running(make_app()) as client:
        response = await client.post("/api/auth/login", json=REP)
    assert response.status_code == 403 and "DEMO_LOGIN" in response.json()["detail"]


@needs_postgres
async def test_wrong_credentials_rejected_and_throttled(db_pool):
    async with running(make_app(use_database=True)) as client:
        wrong = {**CUSTOMER, "account_number": 2}
        statuses = [(await client.post("/api/auth/login", json=wrong)).status_code for _ in range(11)]
    assert statuses[:10] == [401] * 10
    assert statuses[10] == 429


async def test_failed_startup_still_closes_redis():
    from fakeredis import FakeAsyncRedis

    redis = FakeAsyncRedis()
    closed = []
    original = redis.aclose

    async def aclose():
        closed.append(True)
        await original()

    redis.aclose = aclose

    def broken_agent(_tools):
        raise RuntimeError("model config is wrong")

    app = create_app(
        agent_factory=broken_agent, redis_factory=lambda: redis, use_database=False, use_mcp=False
    )
    with pytest.raises(RuntimeError, match="model config"):
        async with app.router.lifespan_context(app):
            pass
    assert closed == [True]


async def test_a_failed_model_call_does_not_lock_the_chat():
    app = make_app("first answer", RuntimeError("provider down"), "third answer")
    async with running(app) as client:
        thread = (await client.post("/api/chat", json={"message": "one"})).json()["thread_id"]
        with pytest.raises(RuntimeError, match="provider down"):
            await client.post("/api/chat", json={"message": "two", "thread_id": thread})
        assert (await client.get(f"/api/chat/{thread}/history")).json()["status"] == "idle"
        third = await client.post("/api/chat", json={"message": "three", "thread_id": thread})
    assert third.json()["reply"] == "third answer"
