import json

import pytest
from fastapi import HTTPException

from music_support.agent.context import SupportContext
from music_support.api.staff import Decision, to_resume
from music_support.api.turns import WAITING_FOR_APPROVAL
from music_support.db.pool import fetch_all
from music_support.redis_ops import approvals
from tests.conftest import needs_postgres
from tests.fakes import tool_call
from tests.helpers import make_app, running

CUSTOMER = {"email": "luisg@embraer.com.br", "account_number": 1}
REP = {"email": "jane@chinookcorp.com", "account_number": 3}
REFUND = {"name": "issue_refund", "args": {"invoice_id": 1, "reason": "dup"}}


def make_approval(**overrides) -> approvals.Approval:
    return approvals.Approval(
        thread_key="customer:1:t",
        context={"role": "customer", "user_id": 1, "name": "Luís"},
        actions=[REFUND],
        **overrides,
    )


async def test_create_publishes_and_claim_is_exclusive(fake_redis):
    pubsub = fake_redis.pubsub()
    await pubsub.subscribe(approvals.CHANNEL)
    await pubsub.get_message(timeout=1)  # subscribe confirmation

    approval = await approvals.create(fake_redis, make_approval())
    event = json.loads((await pubsub.get_message(timeout=1))["data"])
    assert event["event"] == "created" and event["approval"]["approval_id"] == approval.approval_id

    assert [a.approval_id for a in await approvals.list_pending(fake_redis)] == [approval.approval_id]
    assert approval.support_context == SupportContext(role="customer", user_id=1, name="Luís")
    assert await approvals.claim(fake_redis, approval.approval_id) is True
    assert await approvals.claim(fake_redis, approval.approval_id) is False  # second rep loses
    assert await approvals.list_pending(fake_redis) == []


def test_decisions_map_to_middleware_format():
    assert to_resume(Decision(type="approve"), REFUND) == {"type": "approve"}
    assert to_resume(Decision(type="reject", message="no"), REFUND) == {"type": "reject", "message": "no"}
    edited = to_resume(Decision(type="edit", args={"invoice_id": 1, "reason": "dup", "amount": 0.5}), REFUND)
    assert edited["edited_action"]["name"] == "issue_refund"  # name can't be changed by the rep
    with pytest.raises(HTTPException):
        to_resume(Decision(type="edit"), REFUND)


@pytest.fixture
async def invoice(db_pool):
    """One of customer 1's invoices; any refund written by a test is removed afterwards."""
    [row] = await fetch_all("SELECT min(invoice_id) AS id FROM invoice WHERE customer_id = 1")
    yield row["id"]
    async with db_pool.connection() as conn:
        await conn.execute("DELETE FROM refund WHERE invoice_id = %s", (row["id"],))
        await conn.execute("DELETE FROM outbox_email WHERE customer_id = 1 AND subject LIKE 'test-%%'")


@needs_postgres
async def test_refund_waits_for_rep_and_edit_changes_the_amount(invoice):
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
        assert (
            await customer.post("/api/chat", json={"message": "hello?", "thread_id": thread})
        ).status_code == 409
        assert (await customer.get("/api/staff/approvals")).status_code == 403  # customers can't approve

        [pending] = (await rep.get("/api/staff/approvals")).json()
        assert pending["actions"][0]["args"]["invoice_id"] == invoice
        assert pending["context"]["user_id"] == 1

        decision = {
            "decisions": [
                {"type": "edit", "args": {"invoice_id": invoice, "reason": "Duplicate", "amount": 0.5}}
            ]
        }
        resolved = await rep.post(f"/api/staff/approvals/{pending['approval_id']}", json=decision)
        assert resolved.json() == {"reply": "Your refund has been issued.", "pending_approval": False}
        again = await rep.post(
            f"/api/staff/approvals/{pending['approval_id']}", json={"decisions": [{"type": "approve"}]}
        )
        assert again.status_code == 409

        history = (await customer.get(f"/api/chat/{thread}/history")).json()
        assert history["pending_approval"] is False
        assert history["messages"][-1]["text"] == "Your refund has been issued."

    [refund] = await fetch_all(
        "SELECT customer_id, amount::float AS amount FROM refund WHERE invoice_id = %s", (invoice,)
    )
    assert refund == {"customer_id": 1, "amount": 0.5}  # the rep's edit is what ran


@needs_postgres
async def test_rejected_email_is_never_sent(invoice):
    app = make_app(
        tool_call("send_email", {"subject": "test-confirmation", "body": "Hi"}),
        "Understood, I won't send it.",
        use_database=True,
    )
    async with running(app) as customer, running(app) as rep:
        await customer.post("/api/auth/login", json=CUSTOMER)
        await rep.post("/api/auth/login", json=REP)
        await customer.post("/api/chat", json={"message": "Email me a confirmation"})
        [pending] = (await rep.get("/api/staff/approvals")).json()
        decision = {"decisions": [{"type": "reject", "message": "Not needed"}]}
        resolved = await rep.post(f"/api/staff/approvals/{pending['approval_id']}", json=decision)
        assert resolved.json()["reply"] == "Understood, I won't send it."
    assert await fetch_all("SELECT 1 FROM outbox_email WHERE subject = 'test-confirmation'") == []
