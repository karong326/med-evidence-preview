import asyncio
import json
from typing import Any
from uuid import uuid4

import pytest
from langchain.agents import create_agent
from langchain.tools import ToolRuntime
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from med_evidence_agentic_rag.agent.context import UserContext
from med_evidence_agentic_rag.agent.streaming import stream_chat
from med_evidence_agentic_rag.middlewares.query_plan_guard import QueryPlanGuardMiddleware
from med_evidence_agentic_rag.middlewares.tool_call_limit_middleware import (
    build_tool_call_limit_middlewares,
)
from med_evidence_agentic_rag.services.chat_stream import _safe_trace


class MissingPlanModel(BaseChatModel):
    @property
    def _llm_type(self):
        return "local-missing-plan-probe"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if isinstance(messages[-1], HumanMessage):
            reply = AIMessage(content="", tool_calls=[{
                "name": "search_knowledge", "args": {"query": "unplanned query"},
                "id": "direct", "type": "tool_call",
            }])
        else:
            if any('"found": true' in str(item.content) for item in messages
                   if isinstance(item, ToolMessage) and item.name == "search_knowledge"):
                reply = AIMessage(content="The document covers Monday [01-A.1].")
            else:
                reply = AIMessage(content="No matches were found in the library.")
        return ChatResult(generations=[ChatGeneration(message=reply)])


@pytest.mark.parametrize(
    ("queries", "hits", "expected_status"),
    [
        (["hours"], {"hours"}, None),
        (["hours"], set(), "retrieval_empty"),
        (["hours", "fees"], {"hours"}, "retrieval_partial"),
        (["hours"] * 7, set(), "retrieval_incomplete"),
        (["   "], set(), "retrieval_incomplete"),
        (["raises"], set(), "retrieval_incomplete"),
        (["hours", "raises"], {"hours"}, "retrieval_partial"),
        (["a", "b", "c", "d", "e", "f"], {"a"}, "retrieval_partial"),
    ],
)
def test_missing_plan_recovers_once_using_original_question_and_scope(
    queries, hits, expected_status,
):
    original = "What does the selected document say?"
    document_id = uuid4()
    executed = []

    @tool
    def rewrite_queries(question: str) -> str:
        """Produce a controlled query plan."""
        executed.append(("plan", question))
        return json.dumps({"mode": "split", "queries": queries})

    @tool
    async def search_knowledge(
        query: str, runtime: ToolRuntime[UserContext, dict[str, Any]],
    ) -> str:
        """Return controlled retrieval results while recording the actual document scope."""
        executed.append(("search", query, runtime.context["document_id"]))
        if query == "raises":
            raise RuntimeError("private upstream diagnostic")
        evidences = [{
            "citation_id": "01-A.1", "source": "sample", "title": "Synthetic reference",
            "score": 0.9, "content": "Monday", "document_id": str(document_id),
        }] if query in hits else []
        return json.dumps({"query": query, "found": bool(evidences), "evidences": evidences})

    agent = create_agent(
        MissingPlanModel(), tools=[rewrite_queries, search_knowledge], context_schema=UserContext,
        middleware=[*build_tool_call_limit_middlewares(), QueryPlanGuardMiddleware()],
    )

    async def run():
        return [event async for event in stream_chat(
            original, uuid4(), document_id=document_id, agent_input="Enriched input",
            chat_agent=agent,
        )]

    events = asyncio.run(run())
    rejected_plan = len(queries) > 6 or not any(query.strip() for query in queries)
    searched = [] if rejected_plan else queries[:5]
    assert executed == [
        ("plan", original), *(("search", query, str(document_id)) for query in searched),
    ]
    traces = [_safe_trace(event["trace"]) for event in events if event["type"] == "trace"]
    kinds = [trace["kind"] for trace in traces]
    assert kinds.count("tool_blocked") == 1
    assert kinds.count("tool_failed") == ("raises" in queries)
    assert "private upstream diagnostic" not in str(events)
    assert "缺少查询计划" in next(trace["detail"] for trace in traces
                             if trace["kind"] == "tool_blocked")
    assert [kind for kind in kinds if kind.startswith("retrieval_")] == (
        [expected_status] if expected_status else []
    )
    body = "".join(str(event["content"]) for event in events if event["type"] == "answer")
    if expected_status == "retrieval_incomplete":
        assert "检索未完成" in body
        assert "No matches" not in body
    if expected_status == "retrieval_empty":
        assert "检索未命中" in body
    if expected_status == "retrieval_partial":
        assert "仅获得部分证据" in body
    if hits:
        assert "[01-A.1]" in body
        assert all(
            item["document_id"] == str(document_id)
            for event in events if event["type"] == "evidence" for item in event["evidences"]
        )
    assert events[-1] == {"type": "done"}




@pytest.mark.parametrize("phase", ["planning", "search"])
def test_cancellation_stops_automatic_recovery(phase):
    async def scenario():
        started = asyncio.Event()
        cancelled = asyncio.Event()
        executed = []

        async def wait_for_cancellation():
            started.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        @tool
        async def rewrite_queries(question: str) -> str:
            """Wait for cancellation during planning when selected."""
            executed.append("planning")
            if phase == "planning":
                await wait_for_cancellation()
            return '{"mode": "single", "queries": ["hours"]}'

        @tool
        async def search_knowledge(query: str) -> str:
            """Wait for cancellation while searching the planned query."""
            executed.append("search")
            await wait_for_cancellation()
            return '{"query": "hours", "found": false, "evidences": []}'

        agent = create_agent(
            MissingPlanModel(), tools=[rewrite_queries, search_knowledge],
            context_schema=UserContext,
            middleware=[*build_tool_call_limit_middlewares(), QueryPlanGuardMiddleware()],
            checkpointer=InMemorySaver(),
        )
        events = []

        async def consume():
            async for event in stream_chat("What are the hours?", uuid4(), chat_agent=agent):
                events.append(event)

        task = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert cancelled.is_set()
        assert executed == (["planning"] if phase == "planning" else ["planning", "search"])
        assert not any(event["type"] in {"answer", "done"} for event in events)

    asyncio.run(scenario())
