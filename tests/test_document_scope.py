import sys
from types import SimpleNamespace
from uuid import uuid4

from langchain_core.documents import Document

from med_evidence_agentic_rag.rag_retrieval.retrieval import retrieve, visible_chunk
from med_evidence_agentic_rag.services import document_scope


def test_exact_filename_and_selection_distinguish_duplicate_content_and_ambiguous_names():
    owner = uuid4()
    old = SimpleNamespace(id=uuid4(), filename="guide.docx", owner_user_id=owner, status="ready")
    new = SimpleNamespace(id=uuid4(), filename="guide-retest.docx", owner_user_id=owner,
                          status="ready")
    another = SimpleNamespace(id=uuid4(), filename="guide.pdf", owner_user_id=owner,
                              status="ready")
    other = SimpleNamespace(id=uuid4(), filename="foreign.docx", owner_user_id=uuid4(),
                            status="ready")
    files = [old, new, another, other]
    assert document_scope.resolve_scope("请查《guide.docx》", owner, files).id == old.id
    assert document_scope.resolve_scope("guide-retest.docx里的表格？", owner, files).id == new.id
    assert document_scope.resolve_scope("请查《guide》", owner, files).ambiguous
    assert document_scope.resolve_scope("请查《missing.docx》", owner, files).missing
    assert document_scope.resolve_scope("请查《foreign.docx》", owner, files).missing
    assert document_scope.resolve_scope("请查表格", owner, files, document_id=new.id).id == new.id
    assert document_scope.resolve_scope("请查表格", owner, files, document_id=other.id).missing


def test_only_explicit_followups_inherit_existing_conversation_scope():
    assert document_scope.is_file_followup("刚才那份里的表格呢？")
    assert document_scope.is_file_followup("前一份文件的表格")
    assert not document_scope.is_file_followup("请解释伤口观察")
    assert document_scope.requested_filenames("请解释伤口观察") == []
    assert document_scope.requested_filenames("关注《WHO感染控制指南》的内容") == []


def test_explicit_version_marker_and_title_resolve_numbered_copy():
    owner = uuid4()
    def file(name):
        return SimpleNamespace(id=uuid4(), owner_user_id=owner, filename=name, status="ready")

    old = file("03_出院后伤口观察与复诊说明.docx")
    new = file("03_出院后伤口观察与复诊说明__修复复验.docx")
    unrelated = file("03_其他资料__修复复验.docx")
    duplicate = file("03_出院后伤口观察与复诊说明__修复复验(2).docx")
    query = "只找我刚上传、文件名带‘修复复验’的《出院后伤口观察与复诊说明》DOCX"
    assert document_scope.resolve_scope(query, owner, [old, unrelated, new]).id == new.id
    assert document_scope.resolve_scope(query, owner, [old, unrelated]).missing
    assert document_scope.resolve_scope(query, owner, [old, new, duplicate]).ambiguous


def test_scope_intersects_owner_and_document_before_dense_top_k(monkeypatch):
    owner, foreign, target, older = [uuid4() for _ in range(4)]
    records = [
        Document(page_content="same content", metadata={
            "document_id": str(older), "owner_user_id": str(owner), "source": "old.docx",
        }),
        Document(page_content="same content", metadata={
            "document_id": str(target), "owner_user_id": str(owner), "source": "new.docx",
        }),
        Document(page_content="foreign", metadata={
            "document_id": str(target), "owner_user_id": str(foreign), "source": "foreign.docx",
        }),
        Document(page_content="public", metadata={"source_type": "base", "source": "public.txt"}),
    ]

    def lookup(query, *, k, filter):
        assert query == "table"
        assert filter == {
            "$and": [{"document_id": str(target)}, {"owner_user_id": str(owner)}],
        }
        return [(doc, 0.9) for doc in records if visible_chunk(doc.metadata, owner, target)][:k]

    monkeypatch.setitem(
        sys.modules, "med_evidence_agentic_rag.models_and_database.chroma",
        SimpleNamespace(vectorstore=SimpleNamespace(similarity_search_with_relevance_scores=lookup)),
    )
    result = retrieve("table", top_k=1, user_id=owner, document_id=target)
    assert [(e.source, e.document_id) for e in result.evidences] == [("new.docx", str(target))]
    visible_sources = [
        doc.metadata["source"] for doc in records if visible_chunk(doc.metadata, owner, None)
    ]
    assert visible_sources == ["old.docx", "new.docx", "public.txt"]
