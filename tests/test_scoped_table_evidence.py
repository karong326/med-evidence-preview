import json
import sys
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_core.messages import HumanMessage

from med_evidence_agentic_rag.rag_retrieval import reranker
from med_evidence_agentic_rag.rag_retrieval.models import Evidence, RetrievalResult
from med_evidence_agentic_rag.tools.search_knowledge import search_knowledge


@pytest.mark.asyncio
@pytest.mark.parametrize(("question", "scoped", "expected_count"), [
    ("只找我刚上传的《设备巡查说明》DOCX。"
     "请逐行转述其中表格的列名和内容，尤其是首次巡检的例外及复查时间。"
     "请给对应原文引用。", True, 5),
    ("刚才那份里的表格呢？请分别检索“日常巡查”和“维修前需要准备的信息”，"
     "列出各自表头和每一行，并附原文引用。", True, 5),
    ("请解释复诊窗口，把回答排成表格。", True, 3),
    ("请把复诊时间以表格形式呈现。", True, 3),
    ("请逐行转述原文表格。", False, 3),
])
async def test_scoped_source_table_request_keeps_body_and_restores_two_table_chunks(
    monkeypatch, question, scoped, expected_count,
):
    owner, target, other = uuid4(), uuid4(), uuid4()
    prose = ["首次巡检例外", "复查时间", "巡查说明"]
    table = "<table><tr><th>{}</th></tr><tr><td>正文数据</td></tr></table>"
    titles = ("观察时间", "准备信息", "另一个文件", "备选表")
    contents = prose + [table.format(title) for title in titles]
    contents.append("<table><tr><td>单行免责声明</td></tr></table>")
    rows = [Evidence(citation_id=f"E{i}", score=.5, title="文件", source="source.docx",
                     document_id=str(other if i == 5 else target), content=content)
            for i, content in enumerate(contents)]
    def retrieve_fixture(query, **scope):
        expected_scope = {"user_id": owner, **({"document_id": target} if scoped else {})}
        assert scope == expected_scope
        return RetrievalResult(query=query, found=True, evidences=rows)

    monkeypatch.setattr(reranker, "retrieve_hybrid", retrieve_fixture)
    monkeypatch.setitem(sys.modules, "med_evidence_agentic_rag.models_and_database.reranker",
                        SimpleNamespace(reranker=SimpleNamespace(
                            predict=lambda *_a, **_kw: [.99, .98, .97, .91, .9, .96, .89, .95],
                        )))
    context = {"user_id": str(owner)}
    if scoped:
        context["document_id"] = str(target)
    runtime = SimpleNamespace(context=context, state={"messages": [HumanMessage(content=question)]})

    result = json.loads(await search_knowledge.coroutine("巡检例外及复查时间", runtime))

    assert len(result["evidences"]) == expected_count
    assert [row["content"] for row in result["evidences"]] == prose + contents[3:expected_count]
    assert [row["citation_id"] for row in result["evidences"]] == [
        f"01-A.{index}" for index in range(1, expected_count + 1)
    ]
