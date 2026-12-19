import json
import uuid
from contextlib import AsyncExitStack
from types import SimpleNamespace

import pytest
from langchain.messages import ToolMessage
from langchain_core.tools import StructuredTool
from mcp.types import CallToolResult, TextContent

from music_support.agent.builder import build_support_agent
from music_support.agent.context import SupportContext
from music_support.db.pool import fetch_all
from music_support.db.schema import ensure_app_schema
from music_support.mcp_tickets.client import IDENTITY_ARGS, hide_args, inject_identity, open_ticket_tools
from tests.conftest import needs_postgres
from tests.fakes import scripted, tool_call

LUIS = SupportContext(role="customer", user_id=1, name="Luís Gonçalves")


def request(args, context, thread="t-1"):
    runtime = SimpleNamespace(context=context, config={"configurable": {"thread_id": thread}})

    class Request(SimpleNamespace):
        def override(self, **changes):
            return Request(**{**vars(self), **changes})

    return Request(name="create_ticket", args=args, server_name="tickets", runtime=runtime)


async def capture(req):
    seen = {}

    async def handler(r):
        seen.update(r.args)
        return CallToolResult(content=[TextContent(type="text", text="ok")])

    await inject_identity(req, handler)
    return seen


async def test_interceptor_overwrites_spoofed_identity():
    seen = await capture(request({"subject": "x", "customer_id": 7, "thread_id": "evil"}, LUIS, "t-9"))
    assert seen == {"subject": "x", "customer_id": 1, "thread_id": "t-9"}


async def test_interceptor_guests_have_no_customer_id():
    seen = await capture(request({"subject": "x", "customer_id": 7}, SupportContext()))
    assert seen["customer_id"] is None


async def test_interceptor_refuses_calls_without_session():
    req = request({}, None)
    result = await inject_identity(req, lambda r: pytest.fail("must not reach the server"))
    assert result.isError


def test_hide_args_removes_identity_from_schema():
    tool = StructuredTool(
        name="t",
        description="d",
        args_schema={
            "type": "object",
            "properties": {"subject": {"type": "string"}, "customer_id": {"type": "integer"}},
            "required": ["subject", "customer_id"],
        },
        coroutine=lambda **kw: kw,
    )
    schema = hide_args(tool, IDENTITY_ARGS).args_schema
    assert list(schema["properties"]) == ["subject"] and schema["required"] == ["subject"]


async def call(tools, context, thread, name, args):
    agent = build_support_agent(scripted(tool_call(name, args), "done"), extra_tools=tools)
    result = await agent.ainvoke(
        {"messages": [("user", "go")]}, {"configurable": {"thread_id": thread}}, context=context
    )
    content = next(m for m in result["messages"] if isinstance(m, ToolMessage)).content
    if isinstance(content, str):
        return json.loads(content)
    # FastMCP returns a list result as one text block per item.
    items = [json.loads(block["text"]) for block in content]
    return items if len(items) != 1 or isinstance(items[0], list) else items[0]


@needs_postgres
async def test_ticket_lifecycle_over_mcp(db_pool):
    await ensure_app_schema()
    # Open and close the MCP session in this same task: the stdio client uses anyio
    # cancel scopes, which must be exited by the task that entered them.
    thread = f"test-{uuid.uuid4().hex}"
    async with AsyncExitStack() as stack:
        try:
            await check_lifecycle(await open_ticket_tools(stack), thread)
        finally:
            # Only this run's tickets: never other runs' or real ones.
            async with db_pool.connection() as conn:
                await conn.execute("DELETE FROM support_ticket WHERE thread_id = %s", (thread,))


async def check_lifecycle(ticket_tools, thread: str):
    # The model tries to file the ticket for customer 7; the session says customer 1.
    created = await call(
        ticket_tools, LUIS, thread, "create_ticket",
        {"subject": "Double charge", "details": "Invoice charged twice", "urgency": "high", "customer_id": 7},
    )  # fmt: skip
    [row] = await fetch_all("SELECT * FROM support_ticket WHERE ticket_id = %s", (created["ticket_id"],))
    assert row["customer_id"] == 1 and row["thread_id"] == thread and row["urgency"] == "high"

    listed = await call(ticket_tools, LUIS, thread, "list_my_tickets", {})
    listed = listed if isinstance(listed, list) else [listed]
    assert created["ticket_id"] in {t["ticket_id"] for t in listed}

    note = await call(
        ticket_tools,
        LUIS,
        thread,
        "add_ticket_note",
        {"ticket_id": created["ticket_id"], "note": "Any news?"},
    )
    assert note["ok"] is True

    other = SupportContext(role="customer", user_id=2, name="Leonie")
    denied = await call(
        ticket_tools, other, thread, "add_ticket_note", {"ticket_id": created["ticket_id"], "note": "hi"}
    )
    assert denied == {"error": f"Ticket {created['ticket_id']} not found."}


def test_owner_filter_matches_prefixed_thread_for_signed_in_customer():
    from music_support.mcp_tickets.server import _owner_filter

    where, params = _owner_filter(1, "t-1")
    assert "thread_id LIKE '%%:' || %(thread_id)s" in where
    assert params == {"customer_id": 1, "thread_id": "t-1"}

    assert _owner_filter(1, None) == ("customer_id = %(customer_id)s", {"customer_id": 1})
    assert _owner_filter(None, "t-1") == (
        "customer_id IS NULL AND thread_id = %(thread_id)s",
        {"thread_id": "t-1"},
    )
