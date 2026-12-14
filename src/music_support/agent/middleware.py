"""Agent middleware: code that runs around every model call.

Each middleware implements both ``wrap_model_call`` and ``awrap_model_call``.
The FastAPI app runs the agent with ``ainvoke``, which only calls the async
hook; a middleware with just the sync hook would raise NotImplementedError there.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.tools import BaseTool

from music_support.agent.context import SupportContext
from music_support.tools.account import ACCOUNT_TOOLS

ACCOUNT_TOOL_NAMES = {t.name for t in ACCOUNT_TOOLS}


def visible_tools(tools: list[BaseTool], context: SupportContext | None) -> list[BaseTool]:
    """Guests don't see account tools; signed-in customers see everything."""
    if context is not None and context.is_customer:
        return tools
    return [t for t in tools if t.name not in ACCOUNT_TOOL_NAMES]


class AuthGatedTools(AgentMiddleware):
    """Only offer account tools to a signed-in customer.

    Hiding tools keeps the model from trying them; it is not the security
    boundary. The account tools check ``runtime.context`` themselves, so a
    hallucinated call still gets "not signed in".
    """

    @staticmethod
    def _gate(request: ModelRequest) -> ModelRequest:
        return request.override(tools=visible_tools(request.tools, request.runtime.context))

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        return handler(self._gate(request))

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ) -> ModelResponse:
        return await handler(self._gate(request))
