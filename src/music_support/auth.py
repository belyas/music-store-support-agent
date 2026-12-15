"""Sign-in against the Chinook data.

Demo credentials: customers sign in with their email and account number
(``customer_id``); support reps with their email and employee number. Both are
easy to find in the sample data, so this only runs with ``DEMO_LOGIN=true``. A
real store would check a password hash (or an identity provider) instead.
"""

from __future__ import annotations

from music_support.agent.context import SupportContext
from music_support.db.pool import fetch_all


async def authenticate(email: str, account_number: int) -> SupportContext | None:
    rows = await fetch_all(
        """
        SELECT 'customer' AS role, customer_id AS user_id, first_name || ' ' || last_name AS name
        FROM customer WHERE lower(email) = lower(%(email)s) AND customer_id = %(number)s
        UNION ALL
        SELECT 'rep', employee_id, first_name || ' ' || last_name
        FROM employee WHERE lower(email) = lower(%(email)s) AND employee_id = %(number)s
          -- Only support staff can approve refunds, not every employee (IT, managers).
          AND title = 'Sales Support Agent'
        """,
        {"email": email.strip(), "number": account_number},
    )
    return SupportContext(**rows[0]) if rows else None
