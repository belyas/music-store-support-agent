"""Assemble the coordinator agent: specialists, escalation, tickets and middleware."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import BaseTool
from langchain_core.language_models import BaseChatModel

from music_support.agent.classifier import build_classifier
from music_support.agent.context import SupportContext
from music_support.agent.context_window import DropOldImages, summarization, trim_tool_output
from music_support.agent.middleware import EmptyToolResult, ModelRouter, RoleBasedAccess, TriageMiddleware
from music_support.agent.prompts import COORDINATOR_PROMPT
from music_support.agent.specialists import build_specialist_tools
from music_support.agent.state import SupportState
from music_support.config import get_settings
from music_support.llm import get_chat_model
from music_support.tools.actions import ACTION_TOOLS
from music_support.tools.escalation import request_human_agent
from music_support.tools.staff import STAFF_TOOLS


def build_support_agent(
    model: BaseChatModel | None = None,
    checkpointer: Any = None,
    classifier: Any = None,
    extra_tools: Sequence[BaseTool] = (),
    specialist_model: BaseChatModel | None = None,
    strong_model: BaseChatModel | None = None,
    summary_after_tokens: int = 6000,
    trim_tools_after_tokens: int = 4000,
) -> Any:
    """``checkpointer`` stores every conversation turn so a thread can continue later.
    ``classifier`` triages each customer message (defaults to the structured-output one).
    ``extra_tools`` are loaded at startup, e.g. the ticket tools from the MCP server.
    ``specialist_model`` defaults to ``model``. ``strong_model`` takes over for angry,
    urgent or long conversations (defaults to LC_STRONG_MODEL, or ``model`` when a
    model is passed in, as tests do)."""
    if strong_model is None:
        strong_model = model or get_chat_model(get_settings().strong_model)
    model = model or get_chat_model()
    return create_agent(
        model=model,
        tools=[
            *build_specialist_tools(specialist_model or model),
            *ACTION_TOOLS,
            *STAFF_TOOLS,
            request_human_agent,
            *extra_tools,
        ],
        system_prompt=COORDINATOR_PROMPT,
        checkpointer=checkpointer,
        # Each request passes a SupportContext (who is signed in) via `context=`.
        context_schema=SupportContext,
        state_schema=SupportState,
        middleware=[
            TriageMiddleware(classifier or build_classifier()),
            # Tools and prompt per role: guest, customer or support rep.
            RoleBasedAccess(adapt_prompt=True),
            ModelRouter(strong_model),
            # Summaries are written by the fast model: it is a simple task.
            summarization(model, max_tokens=summary_after_tokens),
            trim_tool_output(max_tokens=trim_tools_after_tokens),
            DropOldImages(),
            EmptyToolResult(),
            # Pause before refunds and emails. The graph stops with an interrupt and
            # its state is checkpointed; a support rep later resumes the same thread
            # with approve / edit / reject (see api/staff.py).
            HumanInTheLoopMiddleware(
                interrupt_on={tool.name: True for tool in ACTION_TOOLS},
                description_prefix="Needs staff approval",
            ),
        ],
    )
