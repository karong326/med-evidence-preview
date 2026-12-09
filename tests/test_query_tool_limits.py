"""Exercise the product's tool budgets through real Agent execution and checkpoints."""

import asyncio
import json

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from med_evidence_agentic_rag.middlewares.query_plan_guard import QueryPlanGuardMiddleware
from med_evidence_agentic_rag.middlewares.tool_call_limit_middleware import (
    build_tool_call_limit_middlewares,
)


class BudgetProbeModel(BaseChatModel):
    """Request both budget boundaries, including denied attempts, on every invocation."""

    @property
    def _llm_type(self):
        return "local-budget-probe"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        start = max(i for i, message in enumerate(messages) if isinstance(message, HumanMessage))
        completed = sum(isinstance(message, ToolMessage) for message in messages[start + 1:])
        requests = [
            ("rewrite_queries", {"question": "topic"}),
            ("rewrite_queries", {"question": "another topic"}),
            *(("search_knowledge", {"query": f"q{i}"}) for i in range(1, 7)),
            ("search_knowledge", {"query": "q6"}),
        ]
        if completed < len(requests):
            name, args = requests[completed]
            message = AIMessage(content="", tool_calls=[{
                "name": name, "args": args,
                "id": f"{messages[start].content}-{completed + 1}",
                "type": "tool_call",
            }])
        else:
            message = AIMessage(content="finished using available evidence")
        return ChatResult(generations=[ChatGeneration(message=message)])


def test_query_budgets_block_excess_and_reset_for_the_next_checkpointed_execution():
    executed = []

    @tool
    def rewrite_queries(question: str) -> str:
        """Return a local plan without calling a model."""
        executed.append(("plan", question))
        return json.dumps({"mode": "split", "queries": [f"q{i}" for i in range(1, 7)]})

    @tool
    def search_knowledge(query: str) -> str:
        """Return local evidence without accessing a knowledge store."""
        executed.append(("search", query))
        return "evidence for " + query

    agent = create_agent(
        BudgetProbeModel(),
        tools=[rewrite_queries, search_knowledge],
        middleware=[*build_tool_call_limit_middlewares(), QueryPlanGuardMiddleware()],
        checkpointer=InMemorySaver(),
    )

    async def scenario():
        for turn in ("first", "second"):
            state = await agent.ainvoke(
                {"messages": [HumanMessage(content=turn)]},
                {"configurable": {"thread_id": "same-conversation"}, "recursion_limit": 80},
            )
            messages = state["messages"]
            start = max(i for i, item in enumerate(messages) if isinstance(item, HumanMessage))
            results = [item for item in messages[start + 1:] if isinstance(item, ToolMessage)]
            assert [item.status for item in results] == [
                "success", "error", "success", "success", "success", "success", "success",
                "success", "error",
            ]
            assert results[7].content == "evidence for q6"
            assert results[1].name == "rewrite_queries"
            assert results[8].name == "search_knowledge"
            assert "上限" in results[1].content
            assert "上限" in results[8].content
            assert messages[-1].content == "finished using available evidence"

    asyncio.run(scenario())
    assert executed == [
        ("plan", "topic"),
        ("search", "q1"), ("search", "q2"), ("search", "q3"),
        ("search", "q4"), ("search", "q5"), ("search", "q6"),
    ] * 2
