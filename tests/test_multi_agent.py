from langchain.messages import ToolMessage
from langchain.tools import tool

from music_support.agent.builder import build_support_agent
from music_support.agent.context import SupportContext
from music_support.agent.specialists import _specialist
from tests.conftest import needs_postgres
from tests.fakes import scripted, tool_call
from tests.helpers import fake_classifier

LUIS = SupportContext(role="customer", user_id=1, name="Luís Gonçalves")


def coordinator_tool_names(agent) -> set[str]:
    return set(agent.nodes["tools"].bound.tools_by_name)


def test_coordinator_delegates_instead_of_holding_data_tools():
    agent = build_support_agent(scripted(), classifier=fake_classifier())
    assert coordinator_tool_names(agent) == {
        "ask_billing_specialist",
        "ask_catalog_specialist",
        "ask_policy_specialist",
        "issue_refund",
        "send_email",
        "lookup_customer",
        "request_human_agent",
    }


async def run(context: SupportContext) -> tuple[str, str]:
    # One scripted model plays every agent, in the order the calls happen:
    # coordinator -> billing specialist (tool call, answer) -> coordinator.
    model = scripted(
        tool_call("ask_billing_specialist", {"question": "List the customer's invoices"}),
        tool_call("my_invoices", {"limit": 3}, call_id="call_2"),
        "Billing: here are the invoices.",
        "Here is what billing found.",
    )
    result = await build_support_agent(model, classifier=fake_classifier()).ainvoke(
        {"messages": [("user", "What did I order?")]}, context=context
    )
    specialist_answer = next(m for m in result["messages"] if isinstance(m, ToolMessage)).content
    return specialist_answer, result["messages"][-1].text


@needs_postgres
async def test_billing_specialist_receives_customer_context(db_pool, monkeypatch):
    seen = []
    from music_support.tools import account

    original = account._customer_id
    monkeypatch.setattr(
        account, "_customer_id", lambda runtime: seen.append(runtime.context) or original(runtime)
    )

    specialist_answer, final = await run(LUIS)
    assert seen == [LUIS]  # the specialist's tool saw the signed-in customer
    assert specialist_answer == "Billing: here are the invoices."
    assert final == "Here is what billing found."


async def test_empty_tool_result_reaches_the_model_as_text():
    # Groq rejects a tool message whose content is an empty list.
    @tool
    async def find_nothing(query: str) -> list[dict]:
        """Always finds nothing."""
        return []

    model = scripted(tool_call("find_nothing", {"query": "AC/DC"}), "Nothing found.")
    await _specialist(model, "prompt", [find_nothing]).ainvoke({"messages": [("user", "AC/DC albums?")]})
    tool_message = model.calls[1]["messages"][-1]
    assert isinstance(tool_message, ToolMessage)
    assert tool_message.content == "No results."
