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
]


async def ensure_app_schema() -> None:
    async with get_pool().connection() as conn:
        for statement in APP_SCHEMA:
            await conn.execute(statement)
