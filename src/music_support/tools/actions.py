"""Actions with real consequences: refunds and outgoing emails.

The coordinator's HumanInTheLoopMiddleware pauses the agent before either tool
runs, so a support rep approves, edits or rejects every call. The tools still
validate everything themselves, because an edited call comes from a person
typing JSON and must not be trusted blindly either.
"""

from __future__ import annotations

from decimal import Decimal

from langchain.tools import ToolRuntime, tool
from psycopg.errors import UniqueViolation

from music_support.agent.context import SupportContext
from music_support.db.pool import get_pool

SIGN_IN_REQUIRED = "The customer must be signed in for this action."


def _customer_id(runtime: ToolRuntime[SupportContext]) -> int | None:
    context = runtime.context
    return context.user_id if context and context.is_customer else None


@tool
async def issue_refund(
    invoice_id: int, reason: str, runtime: ToolRuntime[SupportContext], amount: float | None = None
) -> str:
    """Refund one of the signed-in customer's invoices (full amount unless `amount` is
    given). Requires staff approval before it runs."""
    if (customer_id := _customer_id(runtime)) is None:
        return SIGN_IN_REQUIRED
    async with get_pool().connection() as conn, conn.transaction():
        cursor = await conn.execute(
            # FOR UPDATE locks the invoice row until the refund is written, so two
            # concurrent approvals can't both pass the checks below.
            "SELECT total FROM invoice WHERE invoice_id = %s AND customer_id = %s FOR UPDATE",
            (invoice_id, customer_id),
        )
        if (row := await cursor.fetchone()) is None:
            return f"No invoice {invoice_id} found on this account."
        total: Decimal = row["total"]
        refund = Decimal(str(amount)).quantize(Decimal("0.01")) if amount is not None else total
        if not Decimal("0") < refund <= total:
            return f"Refund amount must be between 0.01 and the invoice total ({total})."
        try:
            await conn.execute(
                "INSERT INTO refund (invoice_id, customer_id, amount, reason) VALUES (%s, %s, %s, %s)",
                (invoice_id, customer_id, refund, reason),
            )
        except UniqueViolation:  # the UNIQUE(invoice_id) constraint is the final guard
            return f"Invoice {invoice_id} has already been refunded."
    # Only a record is written here: paying it out is a person's job. Say exactly that,
    # so the model can't promise the customer money is already on its way.
    return f"Refund of {refund} USD for invoice {invoice_id} recorded. A billing rep will process it."


@tool
async def send_email(subject: str, body: str, runtime: ToolRuntime[SupportContext]) -> str:
    """Email the signed-in customer (e.g. a written confirmation). Requires staff approval."""
    if (customer_id := _customer_id(runtime)) is None:
        return SIGN_IN_REQUIRED
    async with get_pool().connection() as conn:
        # The address always comes from the customer record, never from the model,
        # so an email can't be redirected to someone else.
        # ON CONFLICT: a run retried after a crash repeats the same tool call; the
        # email it already queued is kept and not queued twice.
        cursor = await conn.execute(
            """
            INSERT INTO outbox_email (customer_id, to_address, subject, body, tool_call_id)
            SELECT customer_id, email, %s, %s, %s FROM customer WHERE customer_id = %s
            ON CONFLICT (tool_call_id) DO UPDATE SET tool_call_id = EXCLUDED.tool_call_id
            RETURNING to_address
            """,
            (subject, body, runtime.tool_call_id, customer_id),
        )
        row = await cursor.fetchone()
    # The row is an outbox entry for a mail worker (not part of this app) to send.
    return f"Email to {row['to_address']} queued for sending."


ACTION_TOOLS = [issue_refund, send_email]
