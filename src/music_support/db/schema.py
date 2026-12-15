"""Tables the app owns (the Chinook tables come from the seed script).

Each statement is separate: with prepared statements enabled (prepare_threshold=0)
Postgres refuses several commands in one execute call.
"""

from __future__ import annotations

from music_support.db.pool import get_pool

APP_SCHEMA = [
    """
    CREATE TABLE IF NOT EXISTS support_ticket (
        ticket_id   integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        customer_id integer REFERENCES customer (customer_id),  -- NULL for guests
        thread_id   text,                                        -- the chat it came from
        subject     text NOT NULL,
        details     text NOT NULL,
        category    text NOT NULL DEFAULT 'other',
        urgency     text NOT NULL DEFAULT 'medium' CHECK (urgency IN ('low', 'medium', 'high')),
        status      text NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'pending', 'resolved')),
        created_at  timestamptz NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS ticket_note (
        note_id    integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        ticket_id  integer NOT NULL REFERENCES support_ticket (ticket_id) ON DELETE CASCADE,
        author     text NOT NULL,
        body       text NOT NULL,
        created_at timestamptz NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS refund (
        refund_id   integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        invoice_id  integer NOT NULL UNIQUE REFERENCES invoice (invoice_id),  -- one refund per invoice
        customer_id integer NOT NULL REFERENCES customer (customer_id),
        amount      numeric(10, 2) NOT NULL CHECK (amount > 0),
        reason      text NOT NULL,
        created_at  timestamptz NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS approval (
        approval_id text PRIMARY KEY,
        thread_key  text NOT NULL,
        -- The exact paused steps this approval answers: [{"id": interrupt id, "actions": [...]}].
        interrupts  jsonb NOT NULL,
        context     jsonb NOT NULL,  -- the customer's SupportContext, to resume as them
        triage      jsonb,
        status      text NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'processing', 'resolved', 'stale', 'failed')),
        claimed_at  timestamptz,
        created_at  timestamptz NOT NULL DEFAULT now(),
        resolved_at timestamptz
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS outbox_email (
        email_id    integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        customer_id integer NOT NULL REFERENCES customer (customer_id),
        to_address  text NOT NULL,
        subject     text NOT NULL,
        body        text NOT NULL,
        created_at  timestamptz NOT NULL DEFAULT now()
    )
    """,
    # Added after the first release; IF NOT EXISTS upgrades existing databases.
    # 'failed' was added later: recreate the status check so older databases allow it.
    "ALTER TABLE approval DROP CONSTRAINT IF EXISTS approval_status_check",
    "ALTER TABLE approval ADD CONSTRAINT approval_status_check"
    " CHECK (status IN ('pending', 'processing', 'resolved', 'stale', 'failed'))",
    "ALTER TABLE approval ADD COLUMN IF NOT EXISTS claim_token text",
    # The pause an approval answers, as one value: makes creating it idempotent.
    "ALTER TABLE approval ADD COLUMN IF NOT EXISTS interrupt_key text UNIQUE",
    # Fill it in for approvals saved before it existed (same format as approvals.create),
    # or rebuilding one from the chat history would add a duplicate card.
    """
    UPDATE approval SET interrupt_key = (
        SELECT string_agg(i ->> 'id', ',' ORDER BY i ->> 'id') FROM jsonb_array_elements(interrupts) AS i
    )
    WHERE interrupt_key IS NULL
    """,
]


async def ensure_app_schema() -> None:
    async with get_pool().connection() as conn:
        for statement in APP_SCHEMA:
            await conn.execute(statement)
