import asyncio

from music_support.api import staff
from music_support.redis_ops import approvals as notify
from music_support.redis_ops import sessions
from tests.conftest import needs_postgres
from tests.helpers import make_app, running

REP = {"email": "jane@chinookcorp.com", "account_number": 3}


@needs_postgres
async def test_cookie_expiry_slides_with_the_session(db_pool):
    async with running(make_app(use_database=True)) as client:
        await client.post("/api/auth/login", json=REP)
        token = client.cookies.get("session")
        me = await client.get("/api/auth/me")
    # An ordinary request re-sends the same cookie with a fresh Max-Age.
    cookie = me.headers.get("set-cookie", "")
    assert f"session={token}" in cookie and f"Max-Age={sessions.SESSION_TTL_SECONDS}" in cookie


@needs_postgres
async def test_staff_stream_ends_when_the_session_is_gone(db_pool, monkeypatch):
    monkeypatch.setattr(staff, "KEEPALIVE_SECONDS", 0.05)
    app = make_app(use_database=True)
    async with running(app) as client:
        await client.post("/api/auth/login", json=REP)
        token = client.cookies.get("session")
        # The test transport returns the body only once the stream ends, so sign out
        # from the side while the stream is open; the stream must then finish by itself.
        stream = asyncio.create_task(client.get("/api/staff/events"))
        await asyncio.sleep(0.2)
        await sessions.delete_session(app.state.redis, token)
        response = await asyncio.wait_for(stream, timeout=5)
    assert response.status_code == 200
    assert "event: signed-out" in response.text


@needs_postgres
async def test_no_approval_reaches_a_rep_who_signed_out_mid_wait(db_pool, monkeypatch):
    monkeypatch.setattr(staff, "KEEPALIVE_SECONDS", 1)
    app = make_app(use_database=True)
    async with running(app) as client:
        await client.post("/api/auth/login", json=REP)
        token = client.cookies.get("session")
        stream = asyncio.create_task(client.get("/api/staff/events"))
        await asyncio.sleep(0.3)  # the stream is now waiting for a message
        await sessions.delete_session(app.state.redis, token)
        await notify.publish(app.state.redis, "created", {"approval_id": "secret"})
        response = await asyncio.wait_for(stream, timeout=5)
    assert "event: signed-out" in response.text
    assert "secret" not in response.text


@needs_postgres
async def test_queue_polling_does_not_keep_a_rep_signed_in(db_pool):
    app = make_app(use_database=True)
    async with running(app) as client:
        await client.post("/api/auth/login", json=REP)
        key = f"session:{client.cookies.get('session')}"
        await app.state.redis.expire(key, 100)  # as if the rep went idle a while ago

        polled = await client.get("/api/staff/approvals")
        assert polled.status_code == 200 and "set-cookie" not in polled.headers
        assert await app.state.redis.ttl(key) <= 100  # not extended

        await client.get("/api/auth/me")  # real activity does extend it
        assert await app.state.redis.ttl(key) > 100
