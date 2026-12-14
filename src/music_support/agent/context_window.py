"""Keep long conversations within budget: summarize old turns, drop stale tool output.

Both are built-in LangChain middleware; this module only holds our settings
and a summary prompt written for support chats.
"""

from __future__ import annotations

from langchain.agents.middleware import ClearToolUsesEdit, ContextEditingMiddleware, SummarizationMiddleware
from langchain.messages import AnyMessage, HumanMessage
from langchain_core.language_models import BaseChatModel

SUMMARY_PROMPT = """\
Summarize this customer support conversation for the assistant that continues it.
Keep: who the customer is, every order, invoice, ticket or refund mentioned (with ids and
amounts), what was promised, what was already done, and what is still open.
Drop small talk. Use short bullet points.

<messages>
{messages}
</messages>"""


def summarization(
    model: BaseChatModel, max_tokens: int = 6000, keep_messages: int = 12
) -> SummarizationMiddleware:
    """Once the thread passes ``max_tokens``, replace all but the last ``keep_messages``
    with one summary message. This rewrites the saved state, so later turns stay small too.
    It never splits a tool call from its result when choosing where to cut."""
    return SummarizationMiddleware(
        model, trigger=("tokens", max_tokens), keep=("messages", keep_messages), summary_prompt=SUMMARY_PROMPT
    )


def trim_tool_output(max_tokens: int = 4000, keep: int = 3) -> ContextEditingMiddleware:
    """When the prompt passes ``max_tokens``, blank the output of all but the ``keep`` most
    recent tool calls. Only the request sent to the model is edited, not saved state:
    catalog listings and web results are bulky and rarely needed again verbatim."""
    return ContextEditingMiddleware(
        edits=[ClearToolUsesEdit(trigger=max_tokens, keep=keep, placeholder="[older tool output removed]")]
    )


def is_summary(message: AnyMessage) -> bool:
    # SummarizationMiddleware inserts its summary as a HumanMessage tagged like this.
    return isinstance(message, HumanMessage) and message.additional_kwargs.get("lc_source") == "summarization"
