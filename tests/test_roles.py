import pytest

from music_support.agent.builder import build_support_agent
from music_support.agent.context import SupportContext
from music_support.db.pool import fetch_all
from music_support.tools.staff import STAFF_ONLY
from tests.conftest import needs_postgres
from tests.fakes import scripted, tool_call
from tests.helpers import fake_classifier

GUEST = SupportContext()
LUIS = SupportContext(role="customer", user_id=1, name="Luís Gonçalves")
JANE = SupportContext(role="rep", user_id=3, name="Jane Peacock")


async def first_model_call(context: SupportContext) -> dict:
    model = scripted("hi")
    await build_support_agent(model, classifier=fake_classifier()).ainvoke(
        {"messages": [("user", "hello")]}, context=context
    )
    return model.calls[0]


@pytest.mark.parametrize(
    ("context", "sees", "hidden", "prompt_bit"),
    [
        (GUEST, {"ask_catalog_specialist", "request_human_agent"}, {"issue_refund", "ask_billing_specialist", "lookup_customer"}, "not signed in"),
        (LUIS, {"ask_billing_specialist", "issue_refund", "send_email"}, {"lookup_customer"}, "Luís Gonçalves"),
        (JANE, {"lookup_customer", "ask_policy_specialist"}, {"issue_refund", "ask_billing_specialist", "request_human_agent"}, "support rep"),
    ],
)  # fmt: skip
async def test_tools_and_prompt_follow_the_role(context, sees, hidden, prompt_bit):
    call = await first_model_call(context)
    assert sees <= set(call["tools"]) and not hidden & set(call["tools"])
    system = call["messages"][0].text
    assert system.startswith("You are Riff")  # the base prompt is kept
    assert prompt_bit in system


@needs_postgres
async def test_lookup_customer_is_enforced_inside_the_tool(db_pool):
    from music_support.tools.staff import lookup_customer

    async def run(context):
        model = scripted(tool_call("lookup_customer", {"query": "embraer"}), "done")
        result = await build_support_agent(model, classifier=fake_classifier()).ainvoke(
            {"messages": [("user", "find embraer")]}, context=context
        )
        return result["messages"][2].content

    # A customer talks the model into calling the hidden staff tool: still refused.
    assert "staff only" in await run(LUIS)
    found = await lookup_customer.coroutine(query="embraer", runtime=type("R", (), {"context": JANE})())
    [luis] = await fetch_all("SELECT customer_id FROM customer WHERE email = 'luisg@embraer.com.br'")
    assert [c["customer_id"] for c in found] == [luis["customer_id"]]
    assert found[0]["orders"] == 7
    assert (
        await lookup_customer.coroutine(query="x", runtime=type("R", (), {"context": None})()) == STAFF_ONLY
    )
