import uuid

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from music_support.agent.builder import build_support_agent
from tests.conftest import needs_postgres
from tests.fakes import scripted


@needs_postgres
async def test_conversation_survives_a_new_agent_instance(db_pool):
    saver = AsyncPostgresSaver(db_pool)
    await saver.setup()
    config = {"configurable": {"thread_id": f"test-{uuid.uuid4().hex}"}}
    try:
        await build_support_agent(scripted("Hi Ana"), checkpointer=saver).ainvoke(
            {"messages": [("user", "I'm Ana")]}, config
        )
        # A brand-new agent (as after a server restart) picks up the same thread from Postgres.
        restarted = build_support_agent(scripted("You're Ana"), checkpointer=AsyncPostgresSaver(db_pool))
        result = await restarted.ainvoke({"messages": [("user", "Who am I?")]}, config)
        assert [m.text for m in result["messages"]] == ["I'm Ana", "Hi Ana", "Who am I?", "You're Ana"]
    finally:
        await saver.adelete_thread(config["configurable"]["thread_id"])
