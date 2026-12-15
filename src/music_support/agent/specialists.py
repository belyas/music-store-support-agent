"""Specialist agents, each exposed to the coordinator as a single tool.

Splitting the work keeps every agent's prompt and tool list short, which makes
tool choice more reliable than one agent with a dozen tools.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import BaseTool, ToolRuntime, tool
from langchain_core.language_models import BaseChatModel

from music_support.agent.context import SupportContext
from music_support.agent.middleware import EmptyToolResult, RoleBasedAccess
from music_support.agent.prompts import BILLING_PROMPT, CATALOG_PROMPT, POLICY_PROMPT
from music_support.tools.account import ACCOUNT_TOOLS
from music_support.tools.catalog import CATALOG_TOOLS
from music_support.tools.policies import search_policies
from music_support.tools.web import music_web_search


def _specialist(model: BaseChatModel, prompt: str, tools: Sequence[BaseTool], middleware=()) -> Any:
    return create_agent(
        model=model,
        tools=list(tools),
        system_prompt=prompt,
        context_schema=SupportContext,
        middleware=[EmptyToolResult(), *middleware],
    )


def build_billing_agent(model: BaseChatModel) -> Any:
    return _specialist(model, BILLING_PROMPT, ACCOUNT_TOOLS, middleware=[RoleBasedAccess()])


def build_catalog_agent(model: BaseChatModel) -> Any:
    return _specialist(model, CATALOG_PROMPT, [*CATALOG_TOOLS, music_web_search])


def build_policy_agent(model: BaseChatModel) -> Any:
    return _specialist(model, POLICY_PROMPT, [search_policies])


def as_tool(name: str, description: str, agent: Any) -> BaseTool:
    """Wrap a specialist agent so the coordinator can call it like any other tool."""

    @tool(name, description=description)
    async def ask_specialist(question: str, runtime: ToolRuntime[SupportContext]) -> str:
        # Forward the runtime context: without it the billing specialist's account
        # tools would not know who is signed in. The specialist gets no checkpointer
        # and no chat history: each question is answered on its own, which keeps it
        # cheap and stops it from leaking details of earlier turns.
        result = await agent.ainvoke({"messages": [HumanMessage(question)]}, context=runtime.context)
        return result["messages"][-1].text

    return ask_specialist


def build_specialist_tools(model: BaseChatModel) -> list[BaseTool]:
    return [
        as_tool(
            "ask_billing_specialist",
            "Ask about the signed-in customer's own orders, invoices, charges or profile.",
            build_billing_agent(model),
        ),
        as_tool(
            "ask_catalog_specialist",
            "Ask about tracks, albums, artists, genres, prices, best sellers, recommendations "
            "or artist background.",
            build_catalog_agent(model),
        ),
        as_tool(
            "ask_policy_specialist",
            "Ask about store policies: refunds, billing rules, downloads, account, privacy, "
            "gift cards or support hours.",
            build_policy_agent(model),
        ),
    ]
