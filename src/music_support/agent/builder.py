"""Assemble the support agent from its model, prompt and (later) tools and middleware."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain.agents import create_agent
from langchain.tools import BaseTool
from langchain_core.language_models import BaseChatModel

from music_support.agent.classifier import build_classifier
from music_support.agent.context import SupportContext
from music_support.agent.middleware import AuthGatedTools, TriageMiddleware
from music_support.agent.prompts import SUPPORT_PROMPT
from music_support.agent.state import SupportState
from music_support.llm import get_chat_model
from music_support.tools.account import ACCOUNT_TOOLS
from music_support.tools.catalog import CATALOG_TOOLS
from music_support.tools.escalation import request_human_agent
from music_support.tools.policies import search_policies
from music_support.tools.web import music_web_search


def build_support_agent(
    model: BaseChatModel | None = None,
    checkpointer: Any = None,
    classifier: Any = None,
    extra_tools: Sequence[BaseTool] = (),
) -> Any:
    """``checkpointer`` stores every conversation turn so a thread can continue later.
    ``classifier`` triages each customer message (defaults to the structured-output one).
    ``extra_tools`` are loaded at startup, e.g. the ticket tools from the MCP server."""
    return create_agent(
        model=model or get_chat_model(),
        tools=[
            *CATALOG_TOOLS,
            *ACCOUNT_TOOLS,
            search_policies,
            music_web_search,
            request_human_agent,
            *extra_tools,
        ],
        system_prompt=SUPPORT_PROMPT,
        checkpointer=checkpointer,
        # Each request passes a SupportContext (who is signed in) via `context=`.
        context_schema=SupportContext,
        state_schema=SupportState,
        middleware=[TriageMiddleware(classifier or build_classifier()), AuthGatedTools()],
    )
