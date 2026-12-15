from langchain.messages import AIMessage, HumanMessage

from music_support.agent.builder import build_support_agent
from music_support.agent.middleware import latest_user_text
from tests.fakes import scripted, tool_call
from tests.helpers import TRIAGE, fake_classifier, make_app, running


def test_latest_user_text_skips_ai_messages():
    state = {"messages": [HumanMessage("first"), HumanMessage("second"), AIMessage("reply")]}
    assert latest_user_text(state) == "second"


async def test_triage_is_written_to_state_each_turn():
    agent = build_support_agent(scripted("Sorry about that!"), classifier=fake_classifier())
    result = await agent.ainvoke({"messages": [("user", "You charged me twice!")]})
    assert result["triage"] == TRIAGE


async def test_failed_triage_does_not_break_the_turn():
    agent = build_support_agent(scripted("Hello"), classifier=fake_classifier(None))
    result = await agent.ainvoke({"messages": [("user", "hi")]})
    assert result["triage"] is None and result["messages"][-1].text == "Hello"


async def test_escalation_tool_reads_triage_and_writes_state():
    model = scripted(
        tool_call("request_human_agent", {"reason": "Wants a refund manager"}), "A rep will contact you."
    )
    result = await build_support_agent(model, classifier=fake_classifier()).ainvoke(
        {"messages": [("user", "Get me a human now")]}
    )
    assert result["escalation"]["reason"] == "Wants a refund manager"
    assert result["escalation"]["urgency"] == "high"  # taken from the triage in state


async def test_api_reports_triage_and_escalation():
    app = make_app(tool_call("request_human_agent", {"reason": "asked for a person"}), "Connecting you.")
    async with running(app) as client:
        body = (await client.post("/api/chat", json={"message": "human please"})).json()
    assert body["ticket"] == TRIAGE and body["escalated"] is True


async def test_failed_triage_clears_the_previous_turns_triage():
    from langgraph.checkpoint.memory import InMemorySaver

    from music_support.agent.classifier import TicketClassification

    class FailsAfterFirst:
        calls = 0

        async def ainvoke(self, _):
            FailsAfterFirst.calls += 1
            if FailsAfterFirst.calls == 1:
                return TicketClassification(**TRIAGE)
            raise RuntimeError("classifier down")

    agent = build_support_agent(
        scripted("a1", "a2"), checkpointer=InMemorySaver(), classifier=FailsAfterFirst()
    )
    config = {"configurable": {"thread_id": "triage-reset"}}
    first = await agent.ainvoke({"messages": [("user", "I was charged twice!")]}, config)
    assert first["triage"]["summary"] == TRIAGE["summary"]
    second = await agent.ainvoke({"messages": [("user", "What genres do you sell?")]}, config)
    assert second["triage"] is None  # not the billing triage from the first message
