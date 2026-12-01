"""Exercise claim judging with a synthetic provider response and real report/gate."""

import asyncio
import json

import httpx
import pytest

from med_evidence_agentic_rag.evaluation.adapters import ReplayAdapter
from med_evidence_agentic_rag.evaluation.judges import ClaimJudge
from med_evidence_agentic_rag.evaluation.runner import gate, run
from med_evidence_agentic_rag.evaluation.schemas import Case, Observation, RunConfig


@pytest.mark.parametrize("invalid", [False, True])
def test_claim_judge_checks_local_citations_and_preserves_failure_categories(invalid):
    contexts = {
        "01-A.1": "Mode A: 2.5 units only on blue days.",
        "01-A.2": "Mode B is available.",
        "01-A.3": "Mode C: 9 units.",
    }
    answer = (
        "Mode C uses 9 units [01-A.3]. Mode A uses 5.5 units [01-A.1]. "
        "Mode A always uses 2.5 units [01-A.1]. Mode C uses 9 units [01-A.2]."
    )

    def respond(request):
        payload = json.loads(json.loads(request.content)["messages"][1]["content"])
        units = payload["units"]
        assert len(units) == 4
        assert '5.5' in units[1]["text"]
        assert units[3]["evidence"] == {"01-A.2": contexts["01-A.2"]}
        results = [
            ("Mode C uses 9 units", "supported", None, "01-A.3"),
            ("Mode A uses 5.5 units", "contradicted", "numeric_mismatch", "01-A.1"),
            ("Mode A always uses 2.5 units", "contradicted", "missing_condition", "01-A.1"),
            ("Mode C uses 9 units", "insufficient", "misattributed", "01-A.2"),
        ]
        if invalid:
            results[-1] = ("Mode C uses 9 units", "supported", None, "01-A.3")
        content = {"units": [
            {"unit": index, "claims": [
                {"claim": claim, "verdict": verdict, "reason": reason, "citation_id": cid,
                 "quote": contexts[cid]}]}
            for index, (claim, verdict, reason, cid) in enumerate(results, 1)
        ]}
        return httpx.Response(200, json={"choices": [
            {"message": {"content": json.dumps(content)}}
        ]})

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            judge = ClaimJudge("https://example.invalid/v1", "synthetic", "secret",
                               allow_remote=True, client=client)
            result = Observation(id="a", answer=answer, citation_ids=list(contexts),
                                 cited_ids=list(contexts), citation_contexts=contexts)
            return await run([Case(id="a", query="demo")], ReplayAdapter([result]),
                             RunConfig(), judge)

    report = asyncio.run(scenario())
    scores = report["aggregate"]
    if invalid:
        assert report["cases"][0]["error"] == "judge"
        assert scores["claim_support"] is None
    else:
        assert scores["citation_validity"] == 1
        assert scores["claim_support"] == 0.25
        assert scores["claim_numeric_mismatch_rate"] == 0.25
        assert scores["claim_missing_condition_rate"] == 0.25
        assert scores["claim_misattributed_rate"] == 0.25
        assert gate(report, {"claim_support": 0.5}, min_scored_cases={"claim_support": 1}) == [
            "claim_support"
        ]
        assert "blue days" not in json.dumps(report)
