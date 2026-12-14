import pytest

from music_support.agent.builder import build_support_agent
from music_support.agent.middleware import needs_strong_model
from tests.fakes import scripted
from tests.helpers import TRIAGE, fake_classifier

CALM = {**TRIAGE, "urgency": "low", "sentiment": "neutral"}


def state(n_messages=2, **triage):
    return {"messages": [None] * n_messages, "triage": {**CALM, **triage}}


@pytest.mark.parametrize(
    ("s", "strong"),
    [
        (state(), False),
        (state(sentiment="angry"), True),
        (state(urgency="high"), True),
        (state(n_messages=30), True),
        ({"messages": []}, False),  # no triage yet
    ],
)
def test_when_the_strong_model_is_used(s, strong):
    assert needs_strong_model(s, max_messages=24) is strong


@pytest.mark.parametrize(("sentiment", "used"), [("neutral", "fast"), ("angry", "strong")])
async def test_router_swaps_the_model_for_the_turn(sentiment, used):
    fast, strong = scripted("fast reply"), scripted("strong reply")
    agent = build_support_agent(
        fast, strong_model=strong, classifier=fake_classifier({**CALM, "sentiment": sentiment})
    )
    result = await agent.ainvoke({"messages": [("user", "my order is wrong")]})
    assert result["messages"][-1].text == f"{used} reply"
    # The strong model still gets the role-filtered tools, not none.
    called = strong if used == "strong" else fast
    assert "ask_catalog_specialist" in called.calls[0]["tools"]
