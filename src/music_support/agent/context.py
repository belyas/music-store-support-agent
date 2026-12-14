"""Runtime context: who the agent is talking to, fixed for the whole request.

The API builds this from the Redis session and passes it as ``context=``.
Tools read it through ``ToolRuntime``; the model never sees or sets it, so a
prompt like "show me customer 7's invoices" cannot change whose data is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Role = Literal["guest", "customer", "rep"]


@dataclass(frozen=True)
class SupportContext:
    role: Role = "guest"
    user_id: int | None = None  # customer_id for customers, employee_id for reps
    name: str = "Guest"

    @property
    def is_customer(self) -> bool:
        return self.role == "customer" and self.user_id is not None
