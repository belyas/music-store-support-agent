import json

from langchain.messages import ToolMessage

from music_support.agent.context import SupportContext
from music_support.agent.middleware import visible_tools
from music_support.agent.specialists import build_billing_agent
from music_support.db.pool import fetch_all
from music_support.tools.account import ACCOUNT_TOOLS
from music_support.tools.catalog import CATALOG_TOOLS
from tests.conftest import needs_postgres
from tests.fakes import scripted, tool_call

LUIS = SupportContext(role="customer", user_id=1, name="Luís Gonçalves")


async def run_tool(context: SupportContext, name: str, args: dict | None = None):
    """Have a scripted model call one tool, and return what the tool sent back."""
    agent = build_billing_agent(scripted(tool_call(name, args), "done"))
    result = await agent.ainvoke({"messages": [("user", "go")]}, context=context)
    content = next(m for m in result["messages"] if isinstance(m, ToolMessage)).content
    return json.loads(content) if content.startswith(("{", "[")) else content


def test_guests_do_not_see_account_tools():
    tools = [*CATALOG_TOOLS, *ACCOUNT_TOOLS]
    assert visible_tools(tools, SupportContext()) == CATALOG_TOOLS
    assert visible_tools(tools, LUIS) == tools
    assert visible_tools(tools, SupportContext(role="rep", user_id=3)) == CATALOG_TOOLS


@needs_postgres
async def test_my_invoices_lists_only_own_invoices(db_pool):
    invoices = await run_tool(LUIS, "my_invoices", {"limit": 20})
    own = {r["invoice_id"] for r in await fetch_all("SELECT invoice_id FROM invoice WHERE customer_id = 1")}
    assert invoices and {i["invoice_id"] for i in invoices} <= own


@needs_postgres
async def test_cannot_read_another_customers_invoice(db_pool):
    other = (await fetch_all("SELECT min(invoice_id) AS id FROM invoice WHERE customer_id = 2"))[0]["id"]
    result = await run_tool(LUIS, "invoice_details", {"invoice_id": other})
    assert result == {"error": f"No invoice {other} found on this account."}


@needs_postgres
async def test_invoice_details_for_own_invoice(db_pool):
    own = (await fetch_all("SELECT min(invoice_id) AS id FROM invoice WHERE customer_id = 1"))[0]["id"]
    result = await run_tool(LUIS, "invoice_details", {"invoice_id": own})
    assert result["invoice_id"] == own
    assert round(sum(line["price"] * line["quantity"] for line in result["lines"]), 2) == result["total"]


@needs_postgres
async def test_guest_tool_call_is_refused_even_if_hallucinated(db_pool):
    result = await run_tool(SupportContext(), "my_invoices")
    assert "not signed in" in result["error"]
