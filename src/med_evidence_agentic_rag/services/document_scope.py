"""Resolve a private document from a user choice, a filename, or a scoped follow-up."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePath
from uuid import UUID

from med_evidence_agentic_rag.persistence.postgres_tables import DocumentRecord

_EXTENSION = r"\.(?:docx?|pdf|xlsx?|pptx?|txt|md|csv|html?|rtf|tsv)"
_QUOTED = re.compile(r'《([^《》]+)》|「([^「」]+)」|“([^“”]+)”|"([^"]+)"')
_BARE = re.compile(
    rf"([\w()（）\[\]·\-]+{_EXTENSION})(?![A-Z0-9_.])",
    re.IGNORECASE,
)
_FOLLOWUP = re.compile(
    r"(?:刚才|前面|上一轮|前一轮|前一)(?:的)?(?:那|这|一)?(?:份|个文件|个文档)"
    r"|(?:这|该|那)份(?:文件|资料|文档|里)",
)
_VERSION_HINT = re.compile(
    r'文件名(?:中)?(?:带(?:有)?|含(?:有)?|包含)\s*[‘“「\x27"]([^’”」\x27"]+)'
)
_DOCUMENT_TITLE = re.compile(r"《([^《》]+)》")
_NUMBERED_PREFIX = re.compile(r"^\d{1,4}[_\s.\-]+")


@dataclass(frozen=True)
class DocumentScope:
    id: UUID | None = None
    filename: str = ""
    missing: bool = False
    ambiguous: bool = False


def requested_filenames(question: str) -> list[str]:
    quoted = [next(value for value in groups if value) for groups in _QUOTED.findall(question)]
    bare = _BARE.findall(_QUOTED.sub(" ", question))
    return list(dict.fromkeys(name.strip() for name in [*quoted, *bare]
                             if re.search(rf"{_EXTENSION}$", name.strip(), re.IGNORECASE)))


def may_name_file(question: str) -> bool:
    return bool(_QUOTED.search(question) or _BARE.search(question))


def is_file_followup(question: str) -> bool:
    return bool(_FOLLOWUP.search(question))


def resolve_scope(
    question: str,
    owner: UUID,
    documents: Sequence[DocumentRecord],
    *,
    document_id: UUID | None = None,
) -> DocumentScope:
    ready = [doc for doc in documents if doc.owner_user_id == owner and doc.status == "ready"]
    if document_id is not None:
        for doc in ready:
            if doc.id == document_id:
                return DocumentScope(doc.id, doc.filename)
        return DocumentScope(missing=True)

    hint = _VERSION_HINT.search(question)
    title = _DOCUMENT_TITLE.search(question)
    if hint and title:
        marker = hint.group(1).strip().casefold()
        document_title = title.group(1).strip().casefold()
        matching = [
            doc for doc in ready
            if marker in doc.filename.casefold()
            and _NUMBERED_PREFIX.sub("", PurePath(doc.filename).stem.casefold()).startswith(
                (document_title + "_", document_title + "-", document_title + " ",
                 document_title + "(", document_title + "（")
            )
        ]
        if len(matching) == 1:
            return DocumentScope(matching[0].id, matching[0].filename)
        return DocumentScope(missing=not matching, ambiguous=len(matching) > 1)

    names = [name.casefold() for name in requested_filenames(question)]
    quoted = {value.strip().casefold() for groups in _QUOTED.findall(question)
              for value in groups if value}
    matches: dict[UUID, DocumentRecord] = {}
    for name in names:
        exact = [doc for doc in ready if doc.filename.casefold() == name]
        if not exact:
            # Chinese prose often joins a filename to the request without a space.
            exact = [doc for doc in ready if name.endswith(doc.filename.casefold()) and
                     name.removesuffix(doc.filename.casefold()).endswith(
                         ("查", "看", "读", "问", "对照", "上传的", "文件", "资料")
                     )]
        if not exact:
            return DocumentScope(missing=True)
        matches.update((doc.id, doc) for doc in exact)
    for doc in ready:
        if PurePath(doc.filename).stem.casefold() in quoted:
            matches[doc.id] = doc
    if len(matches) > 1:
        return DocumentScope(ambiguous=True)
    if matches:
        selected = next(iter(matches.values()))
        return DocumentScope(selected.id, selected.filename)
    return DocumentScope()
