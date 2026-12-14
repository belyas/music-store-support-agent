"""Account tools: the signed-in customer's own profile, invoices and purchases.

None of these tools take a customer id. The id always comes from
``runtime.context`` (set by the API from the login session), and every query
filters on it, so the model cannot read another customer's data even if a user
asks it to.
"""

from __future__ import annotations

from langchain.tools import ToolRuntime, tool

from music_support.agent.context import SupportContext
from music_support.db.pool import fetch_all

SIGN_IN_REQUIRED = {"error": "The customer is not signed in. Ask them to sign in first."}


def _customer_id(runtime: ToolRuntime[SupportContext]) -> int | None:
    context = runtime.context
    return context.user_id if context and context.is_customer else None


@tool
async def my_profile(runtime: ToolRuntime[SupportContext]) -> dict:
    """Get the signed-in customer's profile: name, email, country and support rep."""
    if (customer_id := _customer_id(runtime)) is None:
        return SIGN_IN_REQUIRED
    rows = await fetch_all(
        """
        SELECT c.first_name, c.last_name, c.email, c.country, c.city,
               e.first_name || ' ' || e.last_name AS support_rep
        FROM customer c LEFT JOIN employee e ON e.employee_id = c.support_rep_id
        WHERE c.customer_id = %(id)s
        """,
        {"id": customer_id},
    )
    return rows[0]


@tool
async def my_invoices(runtime: ToolRuntime[SupportContext], limit: int = 5) -> list[dict] | dict:
    """List the signed-in customer's most recent invoices (orders)."""
    if (customer_id := _customer_id(runtime)) is None:
        return SIGN_IN_REQUIRED
    return await fetch_all(
        """
        SELECT invoice_id, invoice_date::date::text AS date, total::float AS total,
               (SELECT count(*) FROM invoice_line il WHERE il.invoice_id = i.invoice_id)::int AS items
        FROM invoice i
        WHERE customer_id = %(id)s
        ORDER BY invoice_date DESC, invoice_id DESC
        LIMIT %(limit)s
        """,
        {"id": customer_id, "limit": min(max(limit, 1), 20)},
    )


@tool
async def invoice_details(invoice_id: int, runtime: ToolRuntime[SupportContext]) -> dict:
    """Get the tracks, prices and total of one of the signed-in customer's invoices."""
    if (customer_id := _customer_id(runtime)) is None:
        return SIGN_IN_REQUIRED
    rows = await fetch_all(
        """
        SELECT i.invoice_id, i.invoice_date::date::text AS date, i.total::float AS total,
               t.name AS track, ar.name AS artist, il.unit_price::float AS price, il.quantity
        FROM invoice i
        JOIN invoice_line il USING (invoice_id)
        JOIN track t USING (track_id)
        JOIN album al USING (album_id)
        JOIN artist ar USING (artist_id)
        WHERE i.invoice_id = %(invoice)s AND i.customer_id = %(customer)s
        ORDER BY il.invoice_line_id
        """,
        {"invoice": invoice_id, "customer": customer_id},
    )
    # The same answer for "does not exist" and "belongs to someone else", so the
    # tool never confirms that another customer's invoice number is real.
    if not rows:
        return {"error": f"No invoice {invoice_id} found on this account."}
    head = rows[0]
    return {
        "invoice_id": head["invoice_id"],
        "date": head["date"],
        "total": head["total"],
        "lines": [{k: r[k] for k in ("track", "artist", "price", "quantity")} for r in rows],
    }


ACCOUNT_TOOLS = [my_profile, my_invoices, invoice_details]
