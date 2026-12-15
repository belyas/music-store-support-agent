"""Agent middleware: code that runs around every model call.

Each middleware implements both ``wrap_model_call`` and ``awrap_model_call``.
The FastAPI app runs the agent with ``ainvoke``, which only calls the async
hook; a middleware with just the sync hook would raise NotImplementedError there.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.messages import HumanMessage, SystemMessage, ToolMessage
from langchain.tools import BaseTool
from langchain_core.language_models import BaseChatModel
from langgraph.runtime import Runtime

from music_support.agent.context import Role, SupportContext
from music_support.agent.context_window import is_summary
from music_support.agent.state import SupportState
from music_support.tools.account import ACCOUNT_TOOLS

logger = logging.getLogger(__name__)

# Who may be offered each tool. Tools not listed here are offered to everyone.
TOOL_ROLES: dict[str, set[Role]] = {
    **{t.name: {"customer"} for t in ACCOUNT_TOOLS},
    "ask_billing_specialist": {"customer"},
    "issue_refund": {"customer"},
    "send_email": {"customer"},
    "lookup_customer": {"rep"},
    # Reps don't escalate to themselves or open customer tickets from the chat.
    "request_human_agent": {"guest", "customer"},
    "create_ticket": {"guest", "customer"},
    "add_ticket_note": {"guest", "customer"},
    "list_my_tickets": {"guest", "customer"},
}

ROLE_PROMPTS: dict[Role, str] = {
    "guest": (
        "The user is not signed in. For anything about their orders, invoices or refunds, "
        "ask them to sign in first (top right of the page)."
    ),
    "customer": "The user is signed in as the customer {name}. Address them by first name.",
    "rep": (
        "The user is {name}, a Chinook support rep, not a customer. Be brief and factual, "
        "skip the pleasantries, and use lookup_customer to find customer records."
    ),
}


def _role(context: SupportContext | None) -> Role:
    # A "customer" without an id is treated as a guest, like the tools do.
    if context is None or (context.role == "customer" and not context.is_customer):
        return "guest"
    return context.role


def visible_tools(tools: list[BaseTool], context: SupportContext | None) -> list[BaseTool]:
    role = _role(context)
    return [t for t in tools if role in TOOL_ROLES.get(t.name, {role})]


def role_prompt(base: SystemMessage | None, context: SupportContext | None) -> SystemMessage:
    """Append a section about who the agent is talking to, to the agent's own prompt."""
    context = context or SupportContext()
    section = ROLE_PROMPTS[_role(context)].format(name=context.name)
    return SystemMessage(f"{base.text}\n\nWho you are talking to:\n{section}" if base else section)


class RoleBasedAccess(AgentMiddleware):
    """Change the tools (and optionally the prompt) to fit who is signed in.

    Runs before every model call, so a user who signs in mid-conversation gets
    the new tools on their next message. Hiding tools keeps the model from
    trying them; it is not the security boundary: every sensitive tool checks
    ``runtime.context`` itself.
    """

    def __init__(self, adapt_prompt: bool = False) -> None:
        super().__init__()
        self.adapt_prompt = adapt_prompt

    def _adapt(self, request: ModelRequest) -> ModelRequest:
        context = request.runtime.context
        changes: dict[str, Any] = {"tools": visible_tools(request.tools, context)}
        if self.adapt_prompt:
            changes["system_message"] = role_prompt(request.system_message, context)
        return request.override(**changes)

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        return handler(self._adapt(request))

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ) -> ModelResponse:
        return await handler(self._adapt(request))


def latest_user_text(state: SupportState) -> str | None:
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage) and not is_summary(message):
            return message.text
    return None


class TriageMiddleware(AgentMiddleware):
    """Classify the customer's newest message once per turn and keep it in state.

    Runs as ``before_agent`` (once per user turn, before the model/tool loop),
    not ``before_model`` (which would re-classify after every tool call).
    """

    state_schema = SupportState  # registers the `triage` / `escalation` keys

    def __init__(self, classifier: Any) -> None:
        super().__init__()
        self.classifier = classifier

    def before_agent(self, state: SupportState, runtime: Runtime) -> dict[str, Any] | None:
        if not (text := latest_user_text(state)):
            return None
        try:
            return {"triage": self.classifier.invoke({"message": text}).model_dump()}
        except Exception:  # triage is nice to have; never fail the customer's turn
            logger.exception("Ticket classification failed")
            # Clear it rather than return nothing: with a checkpointer, "no update"
            # keeps the previous turn's triage, which would then describe the wrong
            # message (and could route a calm question to the strong model).
            return {"triage": None}

    async def abefore_agent(self, state: SupportState, runtime: Runtime) -> dict[str, Any] | None:
        if not (text := latest_user_text(state)):
            return None
        try:
            return {"triage": (await self.classifier.ainvoke({"message": text})).model_dump()}
        except Exception:
            logger.exception("Ticket classification failed")
            return {"triage": None}


def needs_strong_model(state: SupportState, max_messages: int) -> bool:
    """Angry or urgent customers, and long threads, get the stronger model."""
    triage = state.get("triage") or {}
    return (
        triage.get("sentiment") == "angry"
        or triage.get("urgency") == "high"
        or len(state["messages"]) > max_messages
    )


class ModelRouter(AgentMiddleware):
    """Pick the model per call: a cheap fast one by default, a stronger one when it matters.

    Reads the triage that TriageMiddleware wrote earlier in the same turn, so
    the switch happens on the very message where the customer got angry.
    """

    def __init__(self, strong_model: BaseChatModel, max_messages: int = 24) -> None:
        super().__init__()
        self.strong_model = strong_model
        self.max_messages = max_messages

    def _route(self, request: ModelRequest) -> ModelRequest:
        if needs_strong_model(request.state, self.max_messages):
            # create_agent binds the tools to whatever model the request carries,
            # so swapping the model here keeps the (role-filtered) tools.
            return request.override(model=self.strong_model)
        return request

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        return handler(self._route(request))

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ) -> ModelResponse:
        return await handler(self._route(request))


class EmptyToolResult(AgentMiddleware):
    """A tool that returns ``[]`` becomes a tool message whose content is an empty
    list, and Groq rejects that with a 400. Send the model "No results." instead."""

    @staticmethod
    def _fill(result: Any) -> Any:
        # Tools can also return a Command (request_human_agent): leave those alone.
        if isinstance(result, ToolMessage) and result.content == []:
            result.content = "No results."
        return result

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return self._fill(handler(request))

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        return self._fill(await handler(request))
