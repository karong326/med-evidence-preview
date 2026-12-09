"""Shared user-facing retrieval status for the answer and execution record."""

RETRIEVAL_STATUS_TEXT = {
    "retrieval_incomplete": (
        "检索未完成",
        "本轮有检索未执行或未完成，无法据此判断资料库中是否有相关内容。",
    ),
    "retrieval_empty": (
        "检索未命中",
        "本轮检索已执行，未返回相关原文。",
    ),
    "retrieval_partial": (
        "仅获得部分证据",
        "本轮部分子查询未命中或未完成。请按引用原文核对已支持的内容，其余要点仍缺证据。",
    ),
}
