import asyncio
import uuid

import pytest
from fastapi import HTTPException
from psycopg.types.json import Jsonb

from music_support.api.staff import Decision, resume_command, to_resume
from music_support.api.turns import WAITING_FOR_APPROVAL
from music_support.db import approvals
from music_support.db.pool import fetch_all
from music_support.redis_ops.thread_lock import ThreadBusy, thread_lock
from tests.conftest import needs_postgres
from tests.fakes import tool_call
from tests.helpers import make_app, running

CUSTOMER = {"email": "luisg@embraer.com.br", "account_number": 1}
REP = {"email": "jane@chinookcorp.com", "account_number": 3}
REFUND = {"name": "issue_refund", "args": {"invoice_id": 1, "reason": "dup"}}
EMAIL = {"name": "send_email", "args": {"subject": "s", "body": "b"}}


def test_decisions_map_to_middleware_format():
    assert to_resume(Decision(type="approve"), REFUND) == {"type": "approve"}
    assert to_resume(Decision(type="reject", message="no"), REFUND) == {"type": "reject", "message": "no"}
    edited = to_resume(Decision(type="edit", args={"invoice_id": 1, "reason": "dup", "amount": 0.5}), REFUND)
    assert edited["edited_action"]["name"] == "issue_refund"  # name can't be changed by the rep
    with pytest.raises(HTTPException):
        to_resume(Decision(type="edit"), REFUND)


def test_resume_is_keyed_by_interrupt_id():
    approval = approvals.Approval(
        thread_key="t",
        interrupts=[{"id": "i1", "actions": [REFUND]}, {"id": "i2", "actions": [EMAIL, EMAIL]}],
        context={},
    )
    command = resume_command(approval, ["d1", "d2", "d3"])
    assert command.resume == {"i1": {"decisions": ["d1"]}, "i2": {"decisions": ["d2", "d3"]}}


async def test_thread_lock_allows_one_run_at_a_time(fake_redis):
    async with thread_lock(fake_redis, "t"):
        with pytest.raises(ThreadBusy):
            async with thread_lock(fake_redis, "t"):
                pass
    async with thread_lock(fake_redis, "t"):  # free again after the first run
        pass


@pytest.fixture
async def threads(db_pool):
    """Thread ids used by a test; their approvals are deleted afterwards."""
    used: list[str] = []
    yield used
    async with db_pool.connection() as conn:
        for thread in used:
            await conn.execute("DELETE FROM approval WHERE thread_key LIKE %s", (f"%:{thread}",))


@needs_postgres
async def test_store_claim_is_exclusive_and_leases_expire(threads):
    thread = uuid.uuid4().hex
    threads.append(thread)
    approval, created = await approvals.create(
        approvals.Approval(
            thread_key=f"customer:1:{thread}",
            interrupts=[{"id": f"i-{thread}", "actions": [REFUND]}],
            context={},
        )
    )
    assert created
    assert approval.approval_id in {a.approval_id for a in await approvals.list_pending()}
    first = await approvals.claim(approval.approval_id)
    assert first is not None
    assert await approvals.claim(approval.approval_id) is None  # a second rep loses
    assert approval.approval_id not in {a.approval_id for a in await approvals.list_pending()}

    # The rep's server died mid-decision: once the lease is over, it is open again.
    await fetch_all(
        "UPDATE approval SET claimed_at = now() - interval '1 hour' WHERE approval_id = %s RETURNING 1",
        (approval.approval_id,),
    )
    second = await approvals.claim(approval.approval_id)
    assert second is not None and second.claim_token != first.claim_token

    # The first rep's server wakes up late: its finish/release must not touch the new claim.
    await approvals.finish(first)
    await approvals.release(first)
    assert (await approvals.get(approval.approval_id)).status == "processing"
    await approvals.release(second)
    assert (await approvals.get(approval.approval_id)).status == "pending"


# Unique per run, so cleanup can't touch emails from other runs or real ones.
SUBJECT = f"test-{uuid.uuid4().hex[:8]}"


@pytest.fixture
async def invoice(db_pool):
    """One of customer 1's invoices that has no refund yet, so any refund on it
    afterwards is the test's own and is the only one removed."""
    [row] = await fetch_all(
        "SELECT min(invoice_id) AS id FROM invoice i WHERE customer_id = 1"
        " AND NOT EXISTS (SELECT 1 FROM refund r WHERE r.invoice_id = i.invoice_id)"
    )
    yield row["id"]
    async with db_pool.connection() as conn:
        await conn.execute("DELETE FROM refund WHERE invoice_id = %s", (row["id"],))
        await conn.execute("DELETE FROM outbox_email WHERE subject LIKE %s", (f"{SUBJECT}%",))


async def pending_for(rep, thread: str) -> list[dict]:
    return [
        a for a in (await rep.get("/api/staff/approvals")).json() if a["thread_key"].endswith(f":{thread}")
    ]


@needs_postgres
async def test_refund_waits_for_rep_and_edit_changes_the_amount(invoice, threads):
    app = make_app(
        tool_call("issue_refund", {"invoice_id": invoice, "reason": "Duplicate charge"}),
        "Your refund has been issued.",
        use_database=True,
    )
    async with running(app) as customer, running(app) as rep:
        await customer.post("/api/auth/login", json=CUSTOMER)
        await rep.post("/api/auth/login", json=REP)

        first = (await customer.post("/api/chat", json={"message": "Refund my duplicate order"})).json()
        assert first["pending_approval"] is True and first["reply"] == WAITING_FOR_APPROVAL
        thread = first["thread_id"]
        threads.append(thread)
        hello = await customer.post("/api/chat", json={"message": "hello?", "thread_id": thread})
        assert hello.status_code == 409
        assert (await customer.get(f"/api/chat/{thread}/history")).json()["status"] == "pending_approval"
        assert (await customer.get("/api/staff/approvals")).status_code == 403  # customers can't list
        assert (
            await customer.post("/api/staff/approvals/x", json={"decisions": [{"type": "approve"}]})
        ).status_code == 403  # nor decide

        [pending] = await pending_for(rep, thread)
        assert pending["actions"][0]["args"]["invoice_id"] == invoice
        assert pending["context"]["user_id"] == 1

        edit = {"type": "edit", "args": {"invoice_id": invoice, "reason": "Duplicate", "amount": 0.5}}
        resolved = await rep.post(
            f"/api/staff/approvals/{pending['approval_id']}", json={"decisions": [edit]}
        )
        assert resolved.json() == {"reply": "Your refund has been issued.", "pending_approval": False}
        again = await rep.post(
            f"/api/staff/approvals/{pending['approval_id']}", json={"decisions": [{"type": "approve"}]}
        )
        assert again.status_code == 409

        history = (await customer.get(f"/api/chat/{thread}/history")).json()
        assert history["status"] == "idle"
        state = await app.state.agent.aget_state({"configurable": {"thread_id": pending["thread_key"]}})
        [tool_result] = [m for m in state.values["messages"] if m.type == "tool"]
        assert "recorded" in tool_result.text and "Refunded" not in tool_result.text  # no claim money moved
        assert history["messages"][-1]["text"] == "Your refund has been issued."

    [refund] = await fetch_all(
        "SELECT customer_id, amount::float AS amount FROM refund WHERE invoice_id = %s", (invoice,)
    )
    assert refund == {"customer_id": 1, "amount": 0.5}  # the rep's edit is what ran


@needs_postgres
async def test_rejected_email_is_never_sent(invoice, threads):
    app = make_app(
        tool_call("send_email", {"subject": SUBJECT, "body": "Hi"}),
        "Understood, I won't send it.",
        use_database=True,
    )
    async with running(app) as customer, running(app) as rep:
        await customer.post("/api/auth/login", json=CUSTOMER)
        await rep.post("/api/auth/login", json=REP)
        thread = (await customer.post("/api/chat", json={"message": "Email me a confirmation"})).json()[
            "thread_id"
        ]
        threads.append(thread)
        [pending] = await pending_for(rep, thread)
        decision = {"decisions": [{"type": "reject", "message": "Not needed"}]}
        resolved = await rep.post(f"/api/staff/approvals/{pending['approval_id']}", json=decision)
        assert resolved.json()["reply"] == "Understood, I won't send it."
    assert await fetch_all("SELECT 1 FROM outbox_email WHERE subject = %s", (SUBJECT,)) == []


@needs_postgres
async def test_stale_approval_never_settles_a_later_pause(invoice, threads):
    # Pause A (an email), then after A is decided the agent pauses again for B (a refund).
    app = make_app(
        tool_call("send_email", {"subject": f"{SUBJECT}-a", "body": "a"}, call_id="a"),
        tool_call("issue_refund", {"invoice_id": invoice, "reason": "b"}, call_id="b"),
        "done",
        use_database=True,
    )
    async with running(app) as customer, running(app) as rep:
        await customer.post("/api/auth/login", json=CUSTOMER)
        await rep.post("/api/auth/login", json=REP)
        thread = (await customer.post("/api/chat", json={"message": "go"})).json()["thread_id"]
        threads.append(thread)
        [a] = await pending_for(rep, thread)
        reject = {"decisions": [{"type": "reject", "message": "no"}]}
        assert (await rep.post(f"/api/staff/approvals/{a['approval_id']}", json=reject)).status_code == 200
        [b] = await pending_for(rep, thread)
        assert b["actions"][0]["name"] == "issue_refund"

        # Simulate A coming back (e.g. an old claim whose lease ran out) and a rep approving it.
        await fetch_all(
            "UPDATE approval SET status = 'pending' WHERE approval_id = %s RETURNING 1", (a["approval_id"],)
        )
        stale = await rep.post(
            f"/api/staff/approvals/{a['approval_id']}", json={"decisions": [{"type": "approve"}]}
        )
        assert stale.status_code == 409 and "out of date" in stale.json()["detail"]
        assert (await approvals.get(a["approval_id"])).status == "stale"
        # B is untouched: still waiting, and no refund was made.
        assert [p["approval_id"] for p in await pending_for(rep, thread)] == [b["approval_id"]]
    assert await fetch_all("SELECT 1 FROM refund WHERE invoice_id = %s", (invoice,)) == []


async def test_busy_thread_rejects_a_second_message():
    app = make_app("hi")
    async with running(app) as client:
        first = (await client.post("/api/chat", json={"message": "hello"})).json()
        session = client.cookies.get("session")
        from music_support.agent.context import SupportContext
        from music_support.api.deps import Session, thread_key

        key = thread_key(Session(token=session, context=SupportContext()), first["thread_id"])
        async with thread_lock(app.state.redis, key):
            busy = await client.post("/api/chat", json={"message": "again", "thread_id": first["thread_id"]})
            status = (await client.get(f"/api/chat/{first['thread_id']}/history")).json()["status"]
        assert busy.status_code == 409 and "previous message" in busy.json()["detail"]
        assert status == "processing"  # the page keeps polling while a run holds the thread
        assert (await client.get(f"/api/chat/{first['thread_id']}/history")).json()["status"] == "idle"


async def test_history_never_says_idle_before_the_reply_is_saved():
    # A run finishes (and frees the lock) while history is reading the checkpoint.
    # The snapshot it read is from before the reply, so the status must not be idle.
    app = make_app("hi")
    async with running(app) as client:
        thread = (await client.post("/api/chat", json={"message": "hello"})).json()["thread_id"]
        agent = app.state.agent
        real_get_state = agent.aget_state
        from music_support.agent.context import SupportContext
        from music_support.api.deps import Session, thread_key

        key = thread_key(Session(token=client.cookies.get("session"), context=SupportContext()), thread)
        lock = thread_lock(app.state.redis, key)
        await lock.__aenter__()

        async def finish_during_read(config):
            snapshot = await real_get_state(config)
            await lock.__aexit__(None, None, None)  # the run completes right now
            return snapshot

        agent.aget_state = finish_during_read
        try:
            status = (await client.get(f"/api/chat/{thread}/history")).json()["status"]
        finally:
            agent.aget_state = real_get_state
        assert status == "processing"  # so the page polls once more and gets the reply


@needs_postgres
async def test_action_that_breaks_off_is_marked_failed_and_the_chat_goes_on(invoice, threads, monkeypatch):
    from music_support.api.turns import ACTION_NOT_COMPLETED
    from music_support.tools import actions

    app = make_app(
        tool_call("send_email", {"subject": SUBJECT, "body": "Hi"}),
        "Sorry, that didn't go through. Want me to try again?",
        use_database=True,
    )
    async with running(app) as customer, running(app) as rep:
        await customer.post("/api/auth/login", json=CUSTOMER)
        await rep.post("/api/auth/login", json=REP)
        thread = (await customer.post("/api/chat", json={"message": "Email me"})).json()["thread_id"]
        threads.append(thread)
        [pending] = await pending_for(rep, thread)

        # The rep approves, then the run dies inside the tool: the pause is gone but
        # nothing was queued. That must not count as done.
        def crash():
            raise RuntimeError("database went away")

        monkeypatch.setattr(actions, "get_pool", crash)
        approve = {"decisions": [{"type": "approve"}]}
        failed = await rep.post(f"/api/staff/approvals/{pending['approval_id']}", json=approve)
        monkeypatch.undo()
        assert failed.status_code == 502
        assert (await approvals.get(pending["approval_id"])).status == "failed"
        assert await pending_for(rep, thread) == []

        # The chat is not stuck: the next message goes through, and the model is told
        # the action didn't complete, so it can say so.
        assert (await customer.get(f"/api/chat/{thread}/history")).json()["status"] == "idle"
        reply = await customer.post("/api/chat", json={"message": "Did it work?", "thread_id": thread})
        assert reply.json()["reply"].startswith("Sorry")
        state = await app.state.agent.aget_state({"configurable": {"thread_id": pending["thread_key"]}})
        [result] = [m for m in state.values["messages"] if m.type == "tool"]
        assert result.text == ACTION_NOT_COMPLETED
    assert await fetch_all("SELECT 1 FROM outbox_email WHERE subject = %s", (SUBJECT,)) == []


async def test_thread_lock_is_renewed_while_the_run_goes_on(fake_redis, monkeypatch):
    from music_support.redis_ops import thread_lock as module

    monkeypatch.setattr(module, "LOCK_SECONDS", 0.3)
    async with thread_lock(fake_redis, "slow"):
        await asyncio.sleep(1)  # more than three leases
        assert await module.is_busy(fake_redis, "slow")
        with pytest.raises(ThreadBusy):
            async with thread_lock(fake_redis, "slow"):
                pass
    assert not await module.is_busy(fake_redis, "slow")


@needs_postgres
async def test_a_pause_without_an_approval_is_rebuilt(invoice, threads, db_pool):
    app = make_app(tool_call("issue_refund", {"invoice_id": invoice, "reason": "dup"}), use_database=True)
    async with running(app) as customer, running(app) as rep:
        await customer.post("/api/auth/login", json=CUSTOMER)
        await rep.post("/api/auth/login", json=REP)
        thread = (await customer.post("/api/chat", json={"message": "Refund please"})).json()["thread_id"]
        threads.append(thread)
        [original] = await pending_for(rep, thread)

        # The server died after the pause was saved but before the approval was.
        async with db_pool.connection() as conn:
            await conn.execute("DELETE FROM approval WHERE approval_id = %s", (original["approval_id"],))
        assert await pending_for(rep, thread) == []

        # The customer's page polls history: that puts it back, exactly once.
        for _ in range(2):
            assert (await customer.get(f"/api/chat/{thread}/history")).json()["status"] == "pending_approval"
        [rebuilt] = await pending_for(rep, thread)
        assert rebuilt["actions"] == original["actions"] and rebuilt["context"]["user_id"] == 1


async def test_renewal_errors_never_skip_the_release(fake_redis, monkeypatch):
    from redis.asyncio.lock import Lock
    from redis.exceptions import ConnectionError

    from music_support.redis_ops import thread_lock as module

    async def flaky(self):
        raise ConnectionError("network blip")

    monkeypatch.setattr(module, "LOCK_SECONDS", 0.3)
    monkeypatch.setattr(Lock, "reacquire", flaky)
    async with thread_lock(fake_redis, "flaky"):
        await asyncio.sleep(0.35)  # at least one renewal fails
    assert not await module.is_busy(fake_redis, "flaky")


@needs_postgres
async def test_older_approvals_get_their_interrupt_key(threads, db_pool):
    from music_support.db.schema import ensure_app_schema

    thread = uuid.uuid4().hex
    threads.append(thread)
    old = approvals.Approval(
        thread_key=f"customer:1:{thread}",
        interrupts=[{"id": f"b-{thread}", "actions": [REFUND]}, {"id": f"a-{thread}", "actions": [EMAIL]}],
        context={},
    )
    # Saved the way approvals were before interrupt_key existed.
    await fetch_all(
        "INSERT INTO approval (approval_id, thread_key, interrupts, context) VALUES (%s, %s, %s, %s) RETURNING 1",
        (old.approval_id, old.thread_key, Jsonb(old.interrupts), Jsonb({})),
    )
    await ensure_app_schema()
    _, created = await approvals.create(old)
    assert not created  # matched the upgraded row instead of adding a second one
