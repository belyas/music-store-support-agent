"""Test doubles: a scripted chat model and fake embeddings that never call a provider."""

import hashlib
import random

from langchain.messages import AIMessage
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel


class ScriptedModel(GenericFakeChatModel):
    """Replays scripted replies in order, and records what each model call was given."""

    # Per call: the tool names offered and the messages sent (system prompt first).
    calls: list[dict] = []

    def bind_tools(self, tools, **kwargs):
        self._tools = [getattr(t, "name", None) or getattr(t, "__name__", "") for t in tools]
        return self

    def _generate(self, messages, *args, **kwargs):
        self.calls.append({"tools": getattr(self, "_tools", []), "messages": messages})
        return super()._generate(messages, *args, **kwargs)


def scripted(*replies: AIMessage | str) -> ScriptedModel:
    return ScriptedModel(
        messages=iter([AIMessage(r) if isinstance(r, str) else r for r in replies]), calls=[]
    )


def tool_call(name: str, args: dict | None = None, call_id: str = "call_1") -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args or {}, "id": call_id, "type": "tool_call"}]
    )


class HashEmbeddings(Embeddings):
    """Deterministic fake embeddings: equal text gives an equal vector, no API calls."""

    def __init__(self, size: int) -> None:
        self.size = size

    def _embed(self, text: str) -> list[float]:
        rng = random.Random(hashlib.sha256(text.encode()).digest())
        return [rng.uniform(-1, 1) for _ in range(self.size)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)
