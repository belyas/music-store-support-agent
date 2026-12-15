"""Agent state: data that lives alongside the messages of one conversation thread.

Unlike runtime context (fixed per request), state is saved by the checkpointer
and evolves turn by turn: middleware and tools both read and write it.
"""

from __future__ import annotations

from typing import NotRequired

from langchain.agents import AgentState


class SupportState(AgentState):
    triage: NotRequired[dict | None]  # latest TicketClassification as a dict; None if it failed
    escalation: NotRequired[dict]  # set once the customer asked for a person
