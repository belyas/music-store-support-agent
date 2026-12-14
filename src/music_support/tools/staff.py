"""Tools for support reps chatting with the assistant from the staff side."""

from __future__ import annotations

from langchain.tools import ToolRuntime, tool

from music_support.agent.context import SupportContext
from music_support.db.pool import fetch_all

STAFF_ONLY = {"error": "This tool is for support staff only."}


@tool
async def lookup_customer(query: str, runtime: ToolRuntime[SupportContext]) -> list[dict] | dict:
    """Find customers by email, name or company and show their latest orders (staff only)."""
    # Reps may look up anyone, so unlike the account tools this one takes a search
    # term from the model. The role check is still done here, not just by hiding
    # the tool, because a customer could talk the model into calling it.
    if runtime.context is None or runtime.context.role != "rep":
        return STAFF_ONLY
    return await fetch_all(
        """
        SELECT c.customer_id, c.first_name || ' ' || c.last_name AS name, c.email, c.company, c.country,
               count(i.invoice_id) AS orders, coalesce(sum(i.total), 0)::float AS lifetime_spend,
               max(i.invoice_date)::date::text AS last_order
        FROM customer c LEFT JOIN invoice i ON i.customer_id = c.customer_id
        WHERE c.email ILIKE %(q)s OR c.first_name || ' ' || c.last_name ILIKE %(q)s OR c.company ILIKE %(q)s
        GROUP BY c.customer_id
        ORDER BY c.last_name
        LIMIT 10
        """,
        {"q": f"%{query.strip()}%"},
    )


STAFF_TOOLS = [lookup_customer]
