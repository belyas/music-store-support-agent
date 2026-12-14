"""Assemble the support agent from its model, prompt and (later) tools and middleware."""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel

from music_support.agent.context import SupportContext
from music_support.agent.middleware import AuthGatedTools
from music_support.agent.prompts import SUPPORT_PROMPT
from music_support.llm import get_chat_model
from music_support.tools.account import ACCOUNT_TOOLS
from music_support.tools.catalog import CATALOG_TOOLS


def build_support_agent(model: BaseChatModel | None = None, checkpointer: Any = None) -> Any:
    """``checkpointer`` stores every conversation turn so a thread can continue later."""
    return create_agent(
        model=model or get_chat_model(),
        tools=[*CATALOG_TOOLS, *ACCOUNT_TOOLS],
        system_prompt=SUPPORT_PROMPT,
        checkpointer=checkpointer,
        # Each request passes a SupportContext (who is signed in) via `context=`.
        context_schema=SupportContext,
        middleware=[AuthGatedTools()],
    )
