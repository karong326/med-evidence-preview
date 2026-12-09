"""Require a valid current-turn query plan and recover once when it is missing."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from hashlib import sha256
from typing import Any, cast

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse, ToolCallRequest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from med_evidence_agentic_rag.middlewares.tool_call_limit_middleware import SEARCH_RUN_LIMIT
from med_evidence_agentic_rag.tools.rewrite_queries import QueryPlan
from med_evidence_agentic_rag.utils.logger import setup_logger

logger = setup_logger(__name__)
MISSING_QUERY_PLAN = "missing_query_plan"
RECOVERY_TOOL_FAILED = "query_plan_recovery_tool_failed"
_RECOVERY_PREFIX = "call_mep_"


def _current_turn(messages: Sequence[Any]) -> tuple[str, Sequence[Any]]:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, HumanMessage):
            return (
                message.content if isinstance(message.content, str) else "",
                messages[index + 1 :],
            )
    return "", messages


def _plan_queries(message: ToolMessage) -> list[str]:
    if message.status != "success" or not isinstance(message.content, str):
        return []
    try:
        plan = QueryPlan.model_validate_json(message.content)
    except ValueError:
        return []
    return plan.queries


def allowed_plan_queries(messages: Sequence[object]) -> set[str]:
    """Read the latest valid rewrite result from the current user turn."""
    _, turn = _current_turn(messages)
    for message in reversed(turn):
        if isinstance(message, ToolMessage) and message.name == "rewrite_queries":
            queries = _plan_queries(message)
            if queries:
                return set(queries)
    return set()


def _recovery_call(call_id: str, name: str, args: dict[str, str]) -> ModelResponse[Any]:
    return ModelResponse(result=[AIMessage(content="", tool_calls=[{
        "id": call_id, "name": name, "args": args, "type": "tool_call",
    }])])


class QueryPlanGuardMiddleware(AgentMiddleware[Any, Any, Any]):
    """Keep automatic planning and replay on the same graph and in the same budgets."""

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        input_question, turn = _current_turn(request.messages)
        results = [message for message in turn if isinstance(message, ToolMessage)]
        missing = next(
            (message for message in results if message.artifact == MISSING_QUERY_PLAN), None,
        )
        if missing is None:
            return await handler(request)

        # The blocked attempt remains in the graph and consumes one search slot.
        call_key = sha256(missing.tool_call_id.encode()).hexdigest()[:24]
        prefix = f"{_RECOVERY_PREFIX}{call_key}_"
        rewrites = [message for message in results if message.name == "rewrite_queries"]
        context = request.runtime.context
        fields: Mapping[str, object] = {}
        if isinstance(context, Mapping):
            fields = cast(Mapping[str, object], context)
        question = fields.get("question", input_question)
        if not rewrites and isinstance(question, str) and question.strip():
            return _recovery_call(prefix + "plan", "rewrite_queries", {"question": question})

        if rewrites and rewrites[-1].tool_call_id == prefix + "plan":
            queries = _plan_queries(rewrites[-1])
            searches = [message for message in results if message.name == "search_knowledge"]
            replayed = sum(message.tool_call_id.startswith(prefix) for message in searches)
            if replayed < len(queries) and len(searches) < SEARCH_RUN_LIMIT:
                return _recovery_call(
                    f"{prefix}{replayed}", "search_knowledge", {"query": queries[replayed]},
                )
        return await handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Any,
    ) -> ToolMessage | Any:
        tool_call = request.tool_call
        name = tool_call["name"]
        if name == "search_knowledge":
            query = tool_call["args"].get("query")
            allowed = allowed_plan_queries(request.state.get("messages", []))
            missing = not allowed
            if missing or not isinstance(query, str) or query not in allowed:
                return ToolMessage(
                    content=(
                        "本轮缺少查询计划，已阻止直接检索。"
                        if missing else "该检索词不在本轮查询规划中，已阻止执行。"
                    ),
                    artifact=MISSING_QUERY_PLAN if missing else None,
                    name=name,
                    tool_call_id=tool_call["id"],
                    status="error",
                )
        call_id = tool_call.get("id")
        if not isinstance(call_id, str) or not call_id.startswith(_RECOVERY_PREFIX):
            return await handler(request)
        try:
            return await handler(request)
        except Exception as error:
            logger.warning("Recovery tool failed: %s (%s)", name, type(error).__name__)
            # Cancellation propagates to the stream owner. Operational errors become results
            # so the turn can report incomplete retrieval or retain previously found evidence.
            return ToolMessage(
                content="补规划或知识库检索执行失败。",
                artifact=RECOVERY_TOOL_FAILED,
                name=name,
                tool_call_id=call_id,
                status="error",
            )
