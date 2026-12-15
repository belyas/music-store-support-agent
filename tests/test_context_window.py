from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langgraph.checkpoint.memory import InMemorySaver

from music_support.agent.builder import build_support_agent
from music_support.agent.context_window import is_summary
from music_support.agent.middleware import latest_user_text
from tests.fakes import scripted, tool_call
from tests.helpers import fake_classifier

CONFIG = {"configurable": {"thread_id": "long"}}


def long_history(turns: int) -> list:
    messages = []
    for i in range(turns):
        messages += [
            HumanMessage(f"question {i} " + "lorem " * 80),
            AIMessage(f"answer {i} " + "ipsum " * 80),
        ]
    return messages


async def test_long_threads_are_summarized_in_saved_state():
    # Replies: the summary (written by the same fast model), then the answer.
    model = scripted("- Customer asked about 6 things, all answered.", "Sure, what else?")
    agent = build_support_agent(
        model, checkpointer=InMemorySaver(), classifier=fake_classifier(), summary_after_tokens=500
    )
    await agent.aupdate_state(CONFIG, {"messages": long_history(6)})

    result = await agent.ainvoke({"messages": [HumanMessage("one more thing")]}, CONFIG)

    messages = result["messages"]
    assert is_summary(messages[0]) and "6 things" in messages[0].text
    # What is kept verbatim fits the kept budget (a third of the 500-token trigger).
    kept = messages[1:-1]
    assert kept and count_tokens_approximately(kept) <= 500 // 3
    assert not any(m.text.startswith("question 0") for m in messages)  # oldest turn was folded in
    assert messages[-1].text == "Sure, what else?"
    assert latest_user_text(result) == "one more thing"  # the summary is never mistaken for the user


async def test_old_tool_output_is_trimmed_before_the_model_sees_it():
    bulky = "track " * 400
    history = []
    for i in range(4):
        history += [
            HumanMessage(f"q{i}"),
            tool_call("ask_catalog_specialist", {"question": f"q{i}"}, call_id=f"c{i}"),
            ToolMessage(bulky, tool_call_id=f"c{i}"),
            AIMessage(f"a{i}"),
        ]
    model = scripted("ok")
    agent = build_support_agent(
        model, checkpointer=InMemorySaver(), classifier=fake_classifier(), trim_tools_after_tokens=1000
    )
    await agent.aupdate_state(CONFIG, {"messages": history})
    result = await agent.ainvoke({"messages": [HumanMessage("next")]}, CONFIG)

    sent = [m for m in model.calls[0]["messages"] if isinstance(m, ToolMessage)]
    assert [m.text == bulky for m in sent] == [False, True, True, True]  # oldest one cleared, 3 kept
    # Saved state still has the full output; only the model request was trimmed.
    assert all(m.text == bulky for m in result["messages"] if isinstance(m, ToolMessage))


async def test_a_few_huge_messages_are_summarized_too():
    # Only 4 messages, but far over the budget: counting messages would never summarize this.
    huge = "lorem " * 2000
    model = scripted("- Two long log pastes about a download error.", "Got it.")
    agent = build_support_agent(
        model, checkpointer=InMemorySaver(), classifier=fake_classifier(), summary_after_tokens=500
    )
    history = [HumanMessage(huge), AIMessage(huge), HumanMessage(huge), AIMessage(huge)]
    await agent.aupdate_state(CONFIG, {"messages": history})
    result = await agent.ainvoke({"messages": [HumanMessage("next")]}, CONFIG)
    assert is_summary(result["messages"][0])
    assert not any(m.text == huge for m in result["messages"])
