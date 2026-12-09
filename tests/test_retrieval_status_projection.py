import asyncio
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from med_evidence_agentic_rag.agent.streaming import stream_chat
from med_evidence_agentic_rag.rag_retrieval.models import Evidence, RetrievalResult
from med_evidence_agentic_rag.services.chat_stream import _safe_trace
from med_evidence_agentic_rag.tools.rewrite_queries import QueryPlan


def search_result(query, call_id, hit=False):
    evidence = Evidence(
        citation_id="01-A.1", source="fiction.txt", title="Synthetic reference",
        score=0.9, content="The sample opens on Monday.",
    )
    result = RetrievalResult(query=query, found=hit, evidences=[evidence] if hit else [])
    return ToolMessage(
        content=result.model_dump_json(), name="search_knowledge", tool_call_id=call_id,
    )


def blocked(call_id):
    return ToolMessage(
        content="raw diagnostic is private", name="search_knowledge",
        tool_call_id=call_id, status="error",
    )


@pytest.mark.parametrize(
    ("queries", "results", "kind"),
    [
        ([], [blocked("first")], "retrieval_incomplete"),
        (["hours"], [], "retrieval_incomplete"),
        (["hours"], [search_result("hours", "first")], "retrieval_empty"),
        (["hours", "fees"], [search_result("hours", "first", True)], "retrieval_partial"),
        (["hours", "fees"], [search_result("hours", "first", True), blocked("second")],
         "retrieval_partial"),
        (["hours", "fees"], [search_result("hours", "first", True),
                             search_result("fees", "second")], "retrieval_partial"),
        (["hours"], [search_result("hours", "first", True)], None),
        ([], [], None),
    ],
)
def test_retrieval_status_distinguishes_coverage_from_citations(queries, results, kind):
    class ScriptedAgent:
        async def astream(self, *args, **kwargs):
            if queries:
                plan = QueryPlan(mode="single" if len(queries) == 1 else "split", queries=queries)
                message = ToolMessage(content=plan.model_dump_json(), name="rewrite_queries",
                                      tool_call_id="plan")
                yield {"type": "messages", "data": (message, {"langgraph_node": "tools"})}
            for message in results:
                yield {"type": "messages", "data": (message, {"langgraph_node": "tools"})}
            yield {"type": "messages", "data": (
                AIMessage(content="The sample opens Monday."), {"langgraph_node": "model"},
            )}

    async def run():
        source = stream_chat("synthetic", uuid4(), chat_agent=ScriptedAgent())
        return [event async for event in source]

    events = asyncio.run(run())
    traces = [_safe_trace(event["trace"]) for event in events if event["type"] == "trace"]
    statuses = [trace for trace in traces if trace["kind"].startswith("retrieval_")]
    assert [trace["kind"] for trace in statuses] == ([kind] if kind else [])
    assert "raw diagnostic" not in str(traces)
    if kind == "retrieval_partial":
        evidence = [item for event in events if event["type"] == "evidence"
                    for item in event["evidences"]]
        assert [item["citation_id"] for item in evidence] == ["01-A.1"]
