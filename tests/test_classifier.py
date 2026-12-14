import pytest
from pydantic import ValidationError

from music_support.agent.classifier import TicketClassification, build_classifier
from tests.fakes import scripted, tool_call


async def test_classifier_returns_validated_model():
    args = {"category": "order", "urgency": "low", "sentiment": "neutral", "summary": "Where is my order?"}
    result = await build_classifier(scripted(tool_call("TicketClassification", args))).ainvoke(
        {"message": "where is my order"}
    )
    assert result == TicketClassification(**args)


def test_schema_rejects_unknown_category():
    with pytest.raises(ValidationError):
        TicketClassification(category="weather", urgency="low", sentiment="neutral", summary="x")
