"""Ticket service exposed over MCP (Model Context Protocol).

It runs as its own process, so any MCP client (this app, Claude Desktop, an IDE)
can use the same ticket tools. Start it standalone with::

    uv run python -m music_support.mcp_tickets

``customer_id`` and ``thread_id`` identify the caller. This server trusts them,
so clients must set them from an authenticated session (see client.py), never
from model output.
"""

from __future__ import annotations

import os
from typing import Literal

import psycopg
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from psycopg.rows import dict_row

from music_support.db.schema import APP_SCHEMA

mcp = FastMCP("tickets", log_level="WARNING")  # keep stderr quiet; the app logs requests

Urgency = Literal["low", "medium", "high"]

# Required by OpenAI's MCP directory. All tools only touch our own DB, so openWorld is False.
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)
READ = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)


def connect() -> psycopg.Connection:
    # The parent app passes DATABASE_URL explicitly: an MCP stdio subprocess only
    # inherits a minimal environment, not the app's .env.
    return psycopg.connect(
        os.environ.get("DATABASE_URL", "postgresql://localhost/music_support"),
        row_factory=dict_row,
        autocommit=True,
    )


def ensure_schema() -> None:
    with connect() as conn:
        for statement in APP_SCHEMA:
            conn.execute(statement)


def _owner_filter(customer_id: int | None, thread_id: str | None) -> tuple[str, dict]:
    """Customers own tickets by account; guests only by the chat they opened them in."""
    if customer_id is not None and thread_id is not None:
        return (
            "customer_id = %(customer_id)s AND (thread_id = %(thread_id)s OR thread_id LIKE '%%:' || %(thread_id)s)",
            {"customer_id": customer_id, "thread_id": thread_id},
        )
    if customer_id is not None:
        return "customer_id = %(customer_id)s", {"customer_id": customer_id}
    return "customer_id IS NULL AND thread_id = %(thread_id)s", {"thread_id": thread_id}


@mcp.tool(annotations=WRITE)
def create_ticket(
    subject: str,
    details: str,
    category: str = "other",
    urgency: Urgency = "medium",
    customer_id: int | None = None,
    thread_id: str | None = None,
) -> dict:
    """Open a support ticket for a problem a human needs to handle."""
    with connect() as conn:
        row = conn.execute(
            """
            INSERT INTO support_ticket (customer_id, thread_id, subject, details, category, urgency)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING ticket_id, status, created_at::text
            """,
            (customer_id, thread_id, subject, details, category, urgency),
        ).fetchone()
    return dict(row)


@mcp.tool(annotations=WRITE)
def add_ticket_note(
    ticket_id: int, note: str, customer_id: int | None = None, thread_id: str | None = None
) -> dict:
    """Add information to one of the customer's existing tickets."""
    where, params = _owner_filter(customer_id, thread_id)
    with connect() as conn:
        # Insert only if the ticket belongs to the caller; otherwise nothing is
        # written and we answer "not found" without revealing that it exists.
        row = conn.execute(
            f"""
            INSERT INTO ticket_note (ticket_id, author, body)
            SELECT ticket_id, 'customer', %(note)s FROM support_ticket
            WHERE ticket_id = %(ticket_id)s AND {where}
            RETURNING note_id
            """,
            {"note": note, "ticket_id": ticket_id, **params},
        ).fetchone()
    return {"ok": True, "note_id": row["note_id"]} if row else {"error": f"Ticket {ticket_id} not found."}


@mcp.tool(annotations=READ)
def list_my_tickets(customer_id: int | None = None, thread_id: str | None = None) -> list[dict]:
    """List the customer's support tickets, newest first."""
    where, params = _owner_filter(customer_id, thread_id)
    # if customer_id is not None and thread_id:
    #     # Stored ids look like "customer:1:<thread>", so match the bare thread id too.
    #     where += " AND (thread_id = %(thread_id)s OR thread_id LIKE '%%:' || %(thread_id)s)"
    #     params["thread_id"] = thread_id
    with connect() as conn:
        return conn.execute(
            f"""
            SELECT ticket_id, subject, category, urgency, status, created_at::text
            FROM support_ticket WHERE {where}
            ORDER BY created_at DESC LIMIT 20
            """,
            params,
        ).fetchall()


def main() -> None:
    ensure_schema()
    mcp.run(transport="stdio")
