from med_evidence_agentic_rag.prompts.query_rewrite_prompt import QUERY_REWRITE_PROMPT
from med_evidence_agentic_rag.prompts.system_prompt import SYSTEM_PROMPT


def test_source_table_request_has_a_separate_query_from_prose():
    question = "这份资料的执行时限、异常记录表的字段各是什么？请把答案排成表格。"
    rendered = QUERY_REWRITE_PROMPT.format(question=question)

    assert question in rendered
    assert "把回答排成表格" in rendered
    assert "保留文件名、表名、小节名或字段词" in rendered
    assert "正文事项和需查的不同原文表格各作为独立证据需求" in rendered


def test_source_table_answer_is_limited_to_matching_retrieved_rows():
    assert "根据已命中的对应表头和行" in SYSTEM_PROMPT
    assert "不得用附近正文或其他表格替代" in SYSTEM_PROMPT
    assert "本轮命中的片段未覆盖该表或字段" in SYSTEM_PROMPT
    assert "不得据此断言原文件没有表格" in SYSTEM_PROMPT
