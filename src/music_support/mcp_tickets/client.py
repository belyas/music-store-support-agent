"""Connect the agent to the ticket MCP server.

The server runs as a child process over stdio. One session stays open for the
app's whole lifetime: opening a session per tool call would start a new Python
process each time.
"""

from __future__ import annotations

import copy
import sys
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack

from langchain.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.interceptors import MCPToolCallRequest
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp.types import CallToolResult, TextContent

from music_support.agent.context import SupportContext
from music_support.config import get_settings

SERVER = "tickets"
# Set by inject_identity from the session, so they are hidden from the model.
IDENTITY_ARGS = frozenset({"customer_id", "thread_id"})


async def inject_identity(
    request: MCPToolCallRequest, handler: Callable[[MCPToolCallRequest], Awaitable[CallToolResult]]
) -> CallToolResult:
    """Fill ``customer_id`` and ``thread_id`` from the signed-in session.

    Runs on every MCP tool call, after the model chose the arguments and before
    the request reaches the server. Anything the model put in these fields is
    overwritten, so it can only ever act on the current customer's tickets.
    """
    runtime = request.runtime
    context = getattr(runtime, "context", None)
    if not isinstance(context, SupportContext):
        return CallToolResult(content=[TextContent(type="text", text="No session.")], isError=True)
    thread_id = (getattr(runtime, "config", None) or {}).get("configurable", {}).get("thread_id")
    args = {
        **request.args,
        "customer_id": context.user_id if context.is_customer else None,
        "thread_id": thread_id,
    }
    return await handler(request.override(args=args))


def hide_args(tool: BaseTool, names: frozenset[str]) -> BaseTool:
    """Remove arguments from the JSON schema the model sees (the server still gets them)."""
    schema = copy.deepcopy(tool.args_schema)
    for name in names:
        schema.get("properties", {}).pop(name, None)
    schema["required"] = [r for r in schema.get("required", []) if r not in names]
    tool.args_schema = schema
    return tool


async def open_ticket_tools(stack: AsyncExitStack) -> list[BaseTool]:
    """Start the server, open a session on ``stack`` and return its tools."""
    client = MultiServerMCPClient(
        {
            SERVER: {
                "transport": "stdio",
                # The same interpreter as the app, so the child has the same packages.
                "command": sys.executable,
                "args": ["-m", "music_support.mcp_tickets"],
                "env": {"DATABASE_URL": get_settings().database_url},
            }
        }
    )
    session = await stack.enter_async_context(client.session(SERVER))
    tools = await load_mcp_tools(session, tool_interceptors=[inject_identity], server_name=SERVER)
    return [hide_args(t, IDENTITY_ARGS) for t in tools]
