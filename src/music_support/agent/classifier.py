"""Ticket triage with structured output: free text in, a validated Pydantic object out."""

from __future__ import annotations

from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from music_support.llm import get_chat_model

Category = Literal["billing", "order", "catalog", "account", "policy", "technical", "other"]
Urgency = Literal["low", "medium", "high"]
Sentiment = Literal["positive", "neutral", "frustrated", "angry"]


class TicketClassification(BaseModel):
    """Triage of one customer message."""

    category: Category = Field(description="Main topic of the message")
    urgency: Urgency = Field(description="high = money lost or account blocked; low = general question")
    sentiment: Sentiment = Field(description="How the customer feels")
    summary: str = Field(description="One short sentence, written for a support rep")


CLASSIFIER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "You triage customer support messages for an online music store."),
        ("human", "{message}"),
    ]
)


def build_classifier(model: BaseChatModel | None = None) -> Runnable:
    # with_structured_output turns the schema into a tool the model must call, then
    # parses and validates the arguments, so callers always get a TicketClassification
    # (or an exception), never free text.
    model = model or get_chat_model()
    return CLASSIFIER_PROMPT | model.with_structured_output(TicketClassification)
