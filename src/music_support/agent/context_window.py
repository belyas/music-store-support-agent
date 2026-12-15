"""Keep long conversations within budget: summarize old turns, drop stale tool output.

Both are built-in LangChain middleware; this module only holds our settings
and a summary prompt written for support chats.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from langchain.agents.middleware import (
    AgentMiddleware,
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    ModelRequest,
    ModelResponse,
    SummarizationMiddleware,
)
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


def summarization(model: BaseChatModel, max_tokens: int = 6000) -> SummarizationMiddleware:
    """Once the thread passes ``max_tokens``, fold the older messages into one summary
    and keep the newest third of the budget verbatim. This rewrites the saved state,
    so later turns stay small too. It never splits a tool call from its result.

    The kept part is measured in tokens, not messages: a few huge messages (pasted
    logs, long web results) must trigger a summary just like many short ones."""
    return SummarizationMiddleware(
        model, trigger=("tokens", max_tokens), keep=("tokens", max_tokens // 3), summary_prompt=SUMMARY_PROMPT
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


IMAGE_PLACEHOLDER = {"type": "text", "text": "[an image the customer attached earlier]"}


def without_old_images(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Replace images in all but the newest user message with a short placeholder.

    The saved thread keeps every image, but resending a screenshot on each later
    turn would cost thousands of tokens for something the model already read.
    """
    last_human = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
    result = []
    for i, message in enumerate(messages):
        if i != last_human and isinstance(message, HumanMessage) and isinstance(message.content, list):
            blocks = [IMAGE_PLACEHOLDER if b.get("type") == "image" else b for b in message.content_blocks]
            message = message.model_copy(update={"content": blocks})
        result.append(message)
    return result


class DropOldImages(AgentMiddleware):
    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        return handler(request.override(messages=without_old_images(request.messages)))

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ) -> ModelResponse:
        return await handler(request.override(messages=without_old_images(request.messages)))
