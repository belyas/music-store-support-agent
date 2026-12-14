"""Hand-off to a human: a tool that writes to agent state instead of just returning text."""

from __future__ import annotations

from datetime import UTC, datetime

from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command

from music_support.agent.context import SupportContext


@tool
def request_human_agent(reason: str, runtime: ToolRuntime[SupportContext]) -> Command:
    """Escalate the conversation to a human support rep. Use when the customer asks for a
    person, or when you cannot solve the problem with your tools."""
    triage = runtime.state.get("triage") or {}
    escalation = {
        "reason": reason,
        "urgency": triage.get("urgency", "medium"),
        "requested_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    # A tool normally answers with a ToolMessage. Returning a Command lets it also
    # update other state keys; the ToolMessage must still be included (with the
    # matching tool_call_id), or the model would see a tool call with no answer.
    return Command(
        update={
            "escalation": escalation,
            "messages": [
                ToolMessage(
                    f"Escalated to a human rep with {escalation['urgency']} urgency.",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )
